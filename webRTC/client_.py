
import queue
from collections import deque

import torch
import time # NEW

import asyncio
import sounddevice as sd
import numpy as np
import fractions
from aiortc import RTCPeerConnection, RTCSessionDescription, RTCConfiguration, RTCIceServer
from aiortc.mediastreams import MediaStreamTrack
from av import AudioFrame
import aiohttp

'''
    V4. LE client reçois la transcription avant elle été print par le serveur dans sa console.
        Utilisation de ''RTCDataChannel'' équivalent WebRTC de Websocket qui est un transporteur générique ET bidirectionnel transitant sur la mêem connection
        C'est celui qui fait ''l'offre'' par CreateOffer qui doit créer ce data channel avant de générer l'offre, sinon le SDP ne contiendra pas les infos 
        nécessaires pour que l'autre côté (mon client) sache qu'un data channel doit être négocié.
'''

# VARS 
samplerate = 16000
blocksize  = 8000

audio_queue = queue.Queue(maxsize = 20)      # A process coté client
#transcribe_queue = queue.Queue(maxsize = 10) # A envoyer -> serveur

PRE_BUFFER_CHUNKS = 4 # 2 x 500ms ~1s
pre_buffer = deque(maxlen=PRE_BUFFER_CHUNKS)
was_silent = True  # état précédent, pour détecter la transition

##############################################################################
# --- Filtre RMS ---
RMS_THRESHOLD    = None     # Sera défini après calibrage
SILENCE_TRESHOLD = 3.0      # secondes de silence continu avant de couper l'envoi

silence_start_time = None   # None = pas en silence, sinon timestamp du début du silence

def compute_rms(chunk: np.ndarray) -> float:
    return np.sqrt(np.mean(chunk ** 2))

##############################################################################################

def calibrate_rms_threshold(duration = 50, device = 1):
    """
    Stream de calibrage : 3-5 secondes de silence ambiant pur
    → détermine le seuil RMS adapté à l'environnement
    """
    print(f"\n[CALIBRAGE] App start, Silence svp pendant {duration}s...")
    
    rms_values = []
    
    def calibration_callback(indata, frames, time_info, status):
        chunk = indata.copy().flatten().astype(np.float32)
        rms = compute_rms(chunk)
        rms_values.append(rms)
        print(f"  RMS: {rms:.6f}")
    
    # Stream TEMPORAIRE pour le calibrage
    calib_stream = sd.InputStream(
        samplerate = samplerate,
        device     = device,
        channels   = 1,
        dtype      = 'float32',
        blocksize  = blocksize,
        callback   = calibration_callback
    )
    
    calib_stream.start()
    time.sleep(duration) # Ne bloque pas InputStream qui fonctionne sur un thread séparé géré en interne pas sounddevice
    calib_stream.stop()
    calib_stream.close()
    
    # Calculer les statistiques du bruit ambiant
    noise_mean = np.mean(rms_values)
    noise_std = np.std(rms_values)
    noise_max = np.max(rms_values)
    
    # Seuil = bruit moyen + 3 écarts-types (modéré/robuste)
    # Ou alternativement : bruit_max × 2 (plus simple, moins de faux positifs)
    #threshold = noise_mean + (3 * noise_std)
    threshold = noise_max * 10  # Stratégie alternative
    
    print(f"\n[CALIBRAGE TERMINÉ]")
    print(f"  Bruit moyen:       {noise_mean:.6f}")
    print(f"  Écart-type:        {noise_std:.6f}")
    print(f"  Pic:               {noise_max:.6f}")
    print(f"  → Seuil RMS:       {threshold:.6f}\n")
    
    return threshold

##############################################################################################

samplerate = 48000  # WebRTC/Opus travaille nativement en 48kHz

class MicrophoneTrack(MediaStreamTrack):

    '''
        MediaStreamTrack — l'interface que WebRTC attend

        aiortc (comme tout WebRTC) ne comprend pas nativement sounddevice ou n'importe quelle source audio arbitraire — 
        Il attend un objet qui respecte une interface précise : une classe avec un attribut kind ("audio" ou "video") et une méthode async def recv() qui, 
        à chaque appel, retourne une frame audio prête à l'emploi. C'est un pattern adaptateur : tu ne changes pas sounddevice, tu écris une petite classe qui fait le pont entre 
        "ce que sounddevice produit" et "ce que aiortc attend de lire".
    '''
    kind = "audio"

    def __init__(self, data_path = None):
        super().__init__()
        self._queue = asyncio.Queue()
        self._timestamp = 0
        self.stream     = None

        def callback(indata, frames, time_info, status):
            self._queue.put_nowait(indata.copy())

        if data_path is not None:
            # TEST
            import soundfile as sf
            audio, sr = sf.read(data_path) # audio: np.array, samplerate: int

            # Reéchantilloner
            if sr != samplerate:
                from scipy import signal
                num_samples = int(len(audio) * samplerate / sr)
                audio = signal.resample(audio, num_samples)
            
            # Convertir en int16 (sf.read donne du float [-1, 1])
            audio = np.clip(audio, -1, 1) # replacing values below a minimum with that minimum (-1) and values above a maximum with that maximum (+1)
            audio = (audio * 32767).astype('int16') # float -> int16
            
            # Reshape en (N, 1) pour matcher sounddevice
            if audio.ndim == 1:
                audio = audio.reshape(-1, 1)
            
            # Lancer la tâche qui remplit la queue
            asyncio.create_task(self._stream_file(audio))
        else:
            # REAL
            self.stream = sd.InputStream(
                samplerate=samplerate, channels=1, dtype='int16',
                blocksize=960,  # 20ms à 48kHz, taille standard WebRTC
                callback=callback
            )
            self.stream.start()

    # Override
    async def recv(self):
        data = await self._queue.get()

        '''
            aiortc appelle recv() en boucle, en interne, à un rythme régulier (~toutes les 20ms, la cadence standard WebRTC) — c'est lui qui pilote le rythme, pas toi. 
            Chaque appel doit retourner la frame suivante, sinon aiortc attend (await self._queue.get() bloque jusqu'à ce qu'une donnée soit disponible, exactement comme au bloc 2 avec display_queue).

            AudioFrame:
            vient de la librairie av (PyAV, des bindings Python pour FFmpeg) — aiortc s'appuie dessus pour représenter l'audio de façon compatible avec l'encodage/décodage réseau (Opus). 
            C'est un peu l'équivalent du np.array que tu manipulais directement avec sounddevice/Whisper, mais avec des métadonnées supplémentaires nécessaires pour qu'aiortc sache encoder 
            correctement le flux.
        '''

        frame = AudioFrame(format="s16", layout="mono", samples=len(data)) # format="s16" ~ sounddevice avec dtype='int16' le format d'échantillon, ici chaque échantillon audio est un entier signé sur 16 bits
        frame.planes[0].update(data.tobytes()) # planes c'est la mémoire brute où sont stockés les échantillons. — ici en mono, il n'y a qu'un seul plan, donc [0], .upadte = copie données numpy (converties
                                               # en bytes bruts) dans cette zone mémoire.
        frame.sample_rate = samplerate         # Le taux d'échantillonnage (48000 Hz ici) — nécessaire pour que le décodeur en face sache comment interpréter le rythme des échantillons.
        
        frame.pts = self._timestamp
        frame.time_base = fractions.Fraction(1, samplerate)
        self._timestamp += len(data) # Après chaque frame envoyée, on avance le compteur du nombre total d'échantillons déjà envoyés — donc pts progresse de façon cohérente : 
                                     # frame 1 → pts=0, frame 2 → pts=960, frame 3 → pts=1920, etc. (avec len(data)=960 à chaque fois). Donne au récepteur une horloge cohérente pour reconstituer le flux dans
                                     # le bon ordre.

        return frame

    async def _stream_file(self, audio):
        '''
            # POUR TEST UNIQUEMENT #
            Simule la lecture d'un fichier audio comme la lecture d'un micro
            Lit le fichier par chunks et les place dans la queue avec timing 20ms
        '''
        for i in range(0, len(audio), 960):
            chunk = audio[i:i + 960]
            
            # Padding si le dernier chunk est incomplet
            if len(chunk) < 960:
                chunk = np.pad(chunk, ((0, 960 - len(chunk)), (0, 0)), mode='constant')
            
            self._queue.put_nowait(chunk)
            await asyncio.sleep(0.02)  # Temporiser pour respecter le cadençage 20ms WebRTC
################################################################################################################
################################################################################################################

async def run_client(adress: str, data_path: str):

    '''
        test_data: path
            - uniquement pour la simulation multi client quand un seul micro et un seul matériel.
    '''
    
    # ########## PHASE DE NEGOC
    #pc = RTCPeerConnection()
    ice_config = RTCConfiguration(iceServers=[RTCIceServer("stun:stun.l.google.com:19302")]) # Pour test avec nkgrok et la gestion multi client

    pc = RTCPeerConnection(configuration=ice_config)

    if data_path != 'nope':
        pc.addTrack(MicrophoneTrack(data_path))
    else:
        pc.addTrack(MicrophoneTrack())
        
    # NEW
    channel = pc.createDataChannel(label = "transcription")

    @channel.on("message")
    def on_message(message):
        print(f"m: {message}")
    #
    
    offer = await pc.createOffer()
    await pc.setLocalDescription(offer)
    # NEGOC DE CONNECTION TERMINE ##########

    async with aiohttp.ClientSession() as session:
        async with session.post(adress+"/offer", json={"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}) as resp:
            answer_data = await resp.json()

    answer = RTCSessionDescription(sdp=answer_data["sdp"], type=answer_data["type"])
    await pc.setRemoteDescription(answer)

    print("🎤 Connecté, streaming audio READY ...")
    await asyncio.sleep(3600)  # garde la connexion ouverte
    

import argparse

    
if __name__ == "__main__":

    RMS_THRESHOLD
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--calib-duration", type = float, default = 10, help = "Durée du calibrage en secondes")
    parser.add_argument("--adress", type = str, default = "http://localhost:8000", help = "adresse serveur ngrok a copié")
    parser.add_argument("--data", type = str, default = 'nope', help = "donner audio pour tester pls clients")
    parser.add_argument('--vad', action = argparse.BooleanOptionalAction) #python >3.9 Adding a single argument --foo automatically creates both --foo and --no-foo options, storing True and False.
    #parser.add_argument("--device",         type = int,   default = 1, help = "Numéro du device audio")
    args = parser.parse_args()

    #print(args.vad)
    
    if not args.vad:
        RMS_THRESHOLD = 0.001
    else:
        # 1. CALIBRAGE au démarrag
        RMS_THRESHOLD = calibrate_rms_threshold(
            duration=args.calib_duration,
            #device=args.device
            device = 1 # défaut
        )

    # 2. LANCER LE STREAM avec le seuil calibré
    asyncio.run(run_client(args.adress, args.data))
    
#asyncio.run(stream_audio())
# 1. lancer serveur
# 2.             > python client_.py --adress <adresse ngrok>
# 2. (localhost) > python client_.py