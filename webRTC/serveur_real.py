
'''
    NEWS:
    On passe d'une architecture demo à une architecture un peu plus pro et scalable avec de la gestion de session

    Chaque client a maintenant son propre voice_activity_thread/transcription_thread —> plus de mélange audio entre clients, plus de loterie sur display_queue
'''

# pip install aiortc aiohttp

from fastapi import FastAPI, WebSocket
import queue
import threading
import io
import numpy as np
import requests
import torch

#import sounddevice as sd
import soundfile as sf
import av # NEW

from aiohttp import web
from aiortc import RTCPeerConnection, RTCSessionDescription, RTCConfiguration, RTCIceServer

import json
import asyncio

import uuid

import logging

# LOGS aiortc/aioice
logging.basicConfig(level=logging.INFO)
logging.getLogger("aioice").setLevel(logging.INFO)
#logging.getLogger("aioice").setLevel(logging.DEBUG)

# Il faudra lui donner sa propre adresse avec ngrok, par la suite
WHISPER_SERVER_URL = "http://127.0.0.1:8080/inference"

samplerate = 16000

MAX_ACCUMULATED_CHUNKS = 100  # ~50sec avant forcer transcription
CONFIDENCE             = 0.5 # (lazzy) seuil de confiance pour VAD pour reconnaitre de la parole 
SILENCE_THRESHOLD      = 4  # Nombre de chunk de silence, Modification 8 -> 4 gain en rapidité

PATH = './check.wav'

def test_connection():

    print(f"Test Connection to {WHISPER_SERVER_URL} !")
    with open(PATH, "rb") as f:
        try:
            response = requests.post(
                WHISPER_SERVER_URL,
                files={"file": (PATH, f, "audio/wav")},
                data={"language": "fr", "response_format": "json"}, # langue de retour français
            )
        except requests.RequestException as e:
            print(f"!! [Transcription] Erreur serveur whisper.cpp: {e}")
        else:
            print(f"Connection to {WHISPER_SERVER_URL} Ok !")
            
def transcription_thread(stop_event: threading.Event, transcribe_queue: queue.Queue, loop):

    '''
        Transcription textuel de l'audio détecté
        
        Travail sur transcribe_queue et display_queue désromais passé en argument
    '''
    
    print("[Transcription] Started")
    test_connection()
    
    while not stop_event.is_set():
        try:
            audio_to_transcribe = transcribe_queue.get(timeout=1)
        except queue.Empty:
            continue

        # whisper-server attend un fichier audio (wav), pas un np.array brut
        buffer = io.BytesIO()
        sf.write(buffer, audio_to_transcribe, samplerate, format='WAV')
        buffer.seek(0)
        
        try:
            response = requests.post(
                WHISPER_SERVER_URL,
                files={"file": ("audio.wav", buffer, "audio/wav")},
                data={"language": "fr", "response_format": "json"},
                timeout=30
            )
            response.raise_for_status()
            text = response.json().get("text", "").strip()
            if text:
                # display_queue.put(text)
                loop.call_soon_threadsafe(session.display_queue.put_nowait, text)
        except requests.RequestException as e:
            print(f"!! [Transcription] Erreur serveur whisper.cpp: {e}")

    print("[Transcription] Stopped")

############################### VAD

print("Loading VAD...")
vad_model, utils = torch.hub.load('snakers4/silero-vad', 'silero_vad')
(get_speech_timestamps, _, *_) = utils

def voice_activity_thread(stop_event: threading.Event, audio_queue: queue.Queue, transcribe_queue: queue.Queue):
    
    '''
        VAD thread: détecte parole, accumule chunks, signale quand transcrire

        Travail sur audio_queue
    '''
    
    print("[VAD] Started")
    
    accumulated_audio = [] # Renommé
    silence_counter = 0
    has_speech = False
    nb_chunk_seen = 0
    
    while not stop_event.is_set():
        
        try:
            #print(f"[VAD] audio_queue: {len(audio_queue.queue)}")
            chunk = audio_queue.get(timeout=1)  # (8000 samples,)
            #print(f"[VAD] chunk: {chunk}")
        except queue.Empty:
            continue
        
        # Obtenir les timestamps pour découper plus éfficacement, gain léger, mais peux peêtre faire une différence en temps de calcul, inclus déjà la confiance
        speech_ts = get_speech_timestamps(chunk, vad_model, threshold = CONFIDENCE, sampling_rate = 16000, return_seconds = False)

        #print(speech_ts)
        if speech_ts:
            has_speech = True
            silence_counter = 0
            
            #speech_ts = speech_ts[0] # seul element normalement
            #accumulated_audio.append(chunk[ speech_ts['start']:speech_ts['end'] ])
            accumulated_audio.append(chunk)  #<- chunk ENTIER, pas trimmé
        else:
            silence_counter += 1
            if has_speech:
                accumulated_audio.append(chunk)  # garde un peu de silence pour le contexte
            
        #accumulated.append(1) # +1 chunk
        nb_chunk_seen += 1 # autant mettre ça dans un var qu'une structure de liste 

        # J'élimine mes 2 if précédent avec une var bool
        should_flush = (silence_counter >= SILENCE_THRESHOLD and has_speech) \
                        or nb_chunk_seen >= MAX_ACCUMULATED_CHUNKS
        
        if should_flush and accumulated_audio:
            full_audio = np.concatenate(accumulated_audio)
            
             # Un seul trim, sur le segment complet, avec bien plus de contexte pour le VAD
            trim_ts = get_speech_timestamps(full_audio, vad_model, threshold = CONFIDENCE, sampling_rate = samplerate, return_seconds = False)
            if trim_ts:
                start = trim_ts[0]['start']
                end = trim_ts[-1]['end']  # dernier segment détecté, pas le premier
                audio_to_transcribe = full_audio[start:end]

                try:
                    transcribe_queue.put_nowait(audio_to_transcribe)
                except queue.Full:
                    print("!! [VAD] Transcription en retard, segment ignoré")
                
            accumulated_audio = []
            silence_counter = 0
            has_speech = False
            nb_chunk_seen = 0
    
    print("[VAD] Stopped")
##################################################################################################

class Session:

    '''
        Au lieu de queues et threads globaux, chaque connexion obtient son propre jeu complet et isolé des autres, 
        avec un cycle de vie propre (création à la connexion, nettoyage à la déconnexion).
    '''
    
    def __init__(self, session_id, loop):
        
        self.id = session_id
        self.loop = loop # <-- loop session
        self.audio_queue      = queue.Queue(maxsize=20)
        self.transcribe_queue = queue.Queue(maxsize=10)
        self.display_queue    = asyncio.Queue(maxsize=50) # <-- asyncio.Queue instead of queue.Queue
        self.stop_event = threading.Event()

        self.vad_thread = threading.Thread(
            target=voice_activity_thread,
            args=(self.stop_event, self.audio_queue, self.transcribe_queue),
            daemon=True)
        
        self.transcription_thread = threading.Thread(
            target=transcription_thread,
            args=(self.stop_event, self.transcribe_queue, self.loop),
            daemon=True)
        
        self.vad_thread.start()
        self.transcription_thread.start()
        print(f"[Session {session_id[:8]}] Threads démarrés")

    def stop(self):
        self.stop_event.set()
        self.vad_thread.join(timeout=2)
        self.transcription_thread.join(timeout=5)
        print(f"[Session {self.id[:8]}] Threads arrêtés")

# Dico de session
sessions: dict[str, Session] = {}
################################################################################################

# pc -> session_id, pour le nettoyage à la déconnexion
pcs = dict()

# PARTIE --- Câbler la session à la connexion WebRTC

# Besoinde reconvertir de 48000Hz de RTC à 16000Hz de sounddevice
resampler = av.AudioResampler(format="s16", layout="mono", rate=16000) # Cet objet convertit une AudioFrame d'un format/taux vers un autre — ici de 48000 Hz vers 16000 Hz, en gardant mono et le format s16

TARGET_CHUNK_SAMPLES = 8000  # ~500ms à 16kHz, même granularité qu'au bloc 1
                
async def offer(request):
    params = await request.json()
    offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])

    #pc = RTCPeerConnection()
    ice_config = RTCConfiguration(iceServers=[RTCIceServer("stun:stun.l.google.com:19302")]) # POur nkgrk test et scalability

    pc = RTCPeerConnection(configuration=ice_config)

    # NEw Session
    session_id = str(uuid.uuid4())
    loop = asyncio.get_event_loop()
    session = Session(session_id, loop)
    sessions[session_id] = session
    pcs[pc] = session_id
    #pcs.add(pc)

    @pc.on("track")
    def on_track(track):

        '''
            Remplace notre callback
        '''
        
        print(f"Track reçue: {track.kind}")
        if track.kind == "audio":
            asyncio.ensure_future(process_audio(track, session))
    #FIN
 
    # NEW
    @pc.on("datachannel")
    def on_datachannel(channel):

        '''
            On reçoit le channel que le client a créé, via un événement, comme pour on("track") :
        '''
        
        print(f"DataChannel ouvert: {channel.label}")
    
        # lancer cette coroutine en tâche de fond                    
        asyncio.ensure_future(send_transcriptions(channel, session))  
    #fin

    async def send_transcriptions(channel, session):
        while True:
            text = await session.display_queue.get()  # <-- natively async, not blocking the thread
            if channel.readyState == "open":
                channel.send(text)
    #fin

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():

        '''
            Gère le nettoyage pour éviter une accumulation de threads zombies à chaque déconnexion (vraie fuite de ressources en prod). 
            Dès qu'un client se déconnecte (ferme l'onglet, coupe le script), on arrête proprement ses threads et on libère la session.
        '''
        
        print(f"[Session {session_id[:8]}] État: {pc.connectionState}") # Juste pour suivre chaque client indépendamment lors des testes avec plusieurs clients simultanés.
        if pc.connectionState in ("closed", "failed", "disconnected"):
            session.stop()
            sessions.pop(session_id, None)
            #pcs.pop(pc, None)
            del pcs[pc]
    #fin

    async def process_audio(track, session):

        '''
            Problème de consommation mon VAD attent des chunks de 500ms et WebRTC cadance à 20ms. 
            Donc solution ...
            Plutôt que de pousser chaque petite frame WebRTC individuellement, on les accumule dans un buffer intermédiaire jusqu'à retrouver une granularité proche de celle du bloc 1 (~500ms), 
            puis on pousse ce buffer groupé :
    
            /! Augmente la latence (a mesurer)
        '''
        
        accumulation_buffer = []
        accumulated_samples = 0
    
        while True:
            try:
                frame = await track.recv()
            except Exception:
                break
    
            resampled_frames = resampler.resample(frame)
    
            for resampled_frame in resampled_frames:
                pcm = resampled_frame.to_ndarray()
                chunk = pcm.flatten().astype(np.float32) / 32768.0
    
                accumulation_buffer.append(chunk)
                accumulated_samples += len(chunk)
    
                if accumulated_samples >= TARGET_CHUNK_SAMPLES:
                    full_chunk = np.concatenate(accumulation_buffer)
                    print(f"full_chunk: {full_chunk.shape}")
                    try:
                        session.audio_queue.put_nowait(full_chunk)
                    except queue.Full:
                        print("/! audio_queue pleine, chunk ignoré")

                    # Remise à zéro pour la suite
                    accumulation_buffer = []
                    accumulated_samples = 0
    #fin
    
    await pc.setRemoteDescription(offer)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return web.Response(
        content_type="application/json",
        text=json.dumps({"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}),
    )

""" PLus nécessaire avec le format Session
# Déplacez le lancement du thread dans un événement de démarrage :
async def on_startup(app):
    
    vad_thread = threading.Thread(target=voice_activity_thread, args=(stop_event,), daemon=True) # placer coté client
    transcript_thread = threading.Thread(target=transcription_thread, args=(stop_event,), daemon=True)
    
    vad_thread.start()
    transcript_thread.start()
    
    print("[Pipeline] VAD + Transcription threads démarrés")

    '''
    def print_loop():
        '''
           /!\\ Provisoire : pour l'instant, le texte transcrit part juste en print() côté serveur — parce qu'on n'a pas encore de canal retour vers le client
        '''
        while True:
            text = display_queue.get()
            print(f"m: {text}")
            
    threading.Thread(target=print_loop, daemon=True).start() # thread a part en entière  
    '''      
#

async def stop_pipeline(app):
    stop_event.set()
#
"""
app = web.Application()

app.router.add_post("/offer", offer)
#app.on_startup.append(on_startup)
#app.on_shutdown.append(stop_pipeline)

if __name__ == "__main__":
    web.run_app(app, port=8000)
# FIN
#
# 1.    Démmarer serveur whisper: > cd whispher.cpp & ./build/bin/Release/whisper-server.exe -m models/ggml-medium.bin --host 127.0.0.1 --port 8080
# 2.    Lancer erveur: > python serveur_real.py
# 3.    Note:
#          VAD Silero et Whisper attendent des échantillons en float32 normalisés entre -1 et 1 (convention audio standard), alors que to_ndarray() sur une frame s16 donne des entiers entre -32768 et 
#          32768-1. Sans cette division, l'amplitude serait 32768x trop grande, ce qui casserait complètement le VAD (qui interpréterait tout comme "signal saturé").