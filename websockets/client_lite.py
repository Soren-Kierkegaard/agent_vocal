import asyncio
import websockets
import sounddevice as sd
import numpy as np
import queue
import threading
import torch
import time # NEW

'''
    V3. client avec VAD léger basé sur l'énergie du signal, la charge de travail lourd est intégralemnt déplacé niveau Serveur (serveur_vad_transcript.py)

    Ajout d'un calibrage de la valeur RMS un peu 'smart' basé sur un temps d'écoute de 5-10 secs
'''

# VARS 
samplerate = 16000
blocksize  = 8000

audio_queue = queue.Queue(maxsize = 20)      # A process coté client
transcribe_queue = queue.Queue(maxsize = 10) # A envoyer -> serveur

##############################################################################
# --- Filtre RMS ---
RMS_THRESHOLD    = None     # Sera défini après calibrage
SILENCE_TRESHOLD = 2.0      # secondes de silence continu avant de couper l'envoi

silence_start_time = None   # None = pas en silence, sinon timestamp du début du silence

def compute_rms(chunk: np.ndarray) -> float:
    return np.sqrt(np.mean(chunk ** 2))

##############################################################################################

def calibrate_rms_threshold(duration = 10, device = 1):

    '''
        Stream de calibrage : 5-10 secondes de silence ambiant pur
        → détermine le seuil RMS adapté à l'environnement
    '''
    
    print(f"\n[CALIBRAGE] App is starting, Silence svp pendant {duration}s...")
    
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

def callback(indata, frames, time_info, status):
    #audio_queue.put(indata.copy().flatten().astype(np.float32).tobytes())
    #audio_queue.put(indata.copy().flatten().astype(np.float32))

    global silence_start_time
    
    chunk = indata.copy().flatten().astype(np.float32)
    
    # AJOUT
    rms = compute_rms(chunk)
    is_silent = rms < RMS_THRESHOLD

    if not is_silent:
        # Parole détectée -> reset immédiat, on envoie toujours
        print(f"Parole détectée -> reset immédiat, on envoie toujours")
        silence_start_time = None
        audio_queue.put(chunk.tobytes())
    else:
        if silence_start_time is None:
            # Premier chunk silencieux : démarre le délai de tolérance, on envoie encore
            silence_start_time = time.time() # tps en sec
            audio_queue.put(chunk.tobytes())
        else:
            elapsed_silence = time.time() - silence_start_time
            if elapsed_silence < SILENCE_TRESHOLD:
                # Encore dans la fenêtre de tolérance : on envoie
                audio_queue.put(chunk.tobytes())
            else:
                # Silence confirmé au-delà du seuil : on ne transmet plus
                pass

async def stream_audio():
    async with websockets.connect("ws://localhost:8000/ws_audio") as ws:
        stream = sd.InputStream(
            samplerate = samplerate,
            device = 1,
            channels = 1, 
            dtype = 'float32',
            blocksize = blocksize, 
            callback = callback
        )
        stream.start()
        print(f"🎤 Streaming vers le serveur via default device: {sd.query_devices()[1]}")
 
        # Correction = Envoi et récéption de transcription doivent opéré simultanément
        async def send_audio():
            while True:
                chunk_bytes = await asyncio.get_event_loop().run_in_executor(None, audio_queue.get)
                #await ws.send(chunk_bytes.tobytes())
                await ws.send(chunk_bytes) # tobytes directement dans le callback

        async def receive_text():
            while True:
                text = await ws.recv()
                print(f"- {text}")

        await asyncio.gather(send_audio(), receive_text())

import argparse

async def main():
    global RMS_THRESHOLD
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--calib-duration", type = float, default = 10, help = "Durée du calibrage en secondes")
    #parser.add_argument("--device",         type = int,   default = 1, help = "Numéro du device audio")
    args = parser.parse_args()

    # 1. CALIBRAGE au démarrag
    RMS_THRESHOLD = calibrate_rms_threshold(
        duration=args.calib_duration,
        #device=args.device
        device = 1 # défaut
    )

    # 2. LANCER LE STREAM avec le seuil calibré
    await stream_audio()
    
if __name__ == "__main__":
    asyncio.run(main())
#asyncio.run(stream_audio())
# launch: > python client_lite.py