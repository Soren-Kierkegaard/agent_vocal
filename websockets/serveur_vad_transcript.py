
from fastapi import FastAPI, WebSocket
import queue
import threading
import io
import numpy as np
import requests
import torch

import sounddevice as sd
import soundfile as sf

import asyncio

WHISPER_SERVER_URL = "http://127.0.0.1:8080/inference"

samplerate = 16000

audio_queue      = queue.Queue(maxsize = 10)
transcribe_queue = queue.Queue(maxsize = 10)
display_queue    = queue.Queue(maxsize = 50)

MAX_ACCUMULATED_CHUNKS = 100  # ~50sec avant forcer transcription
CONFIDENCE             = 0.5 # (lazzy) seuil de confiance pour VAD pour reconnaitre de la parole 
SILENCE_THRESHOLD      = 2  # Nombre de chunk de silence, Modification 8 -> 2 gain en rapidité

def transcription_thread(stop_event: threading.Event):

    '''
        Transcription textuel de l'audio détecté
        
        Travail sur transcribe_queue
    '''
    
    print("[Transcription] Started")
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
                display_queue.put(text)
        except requests.RequestException as e:
            print(f"!! [Transcription] Erreur serveur whisper.cpp: {e}")

    print("[Transcription] Stopped")

############################### VAD

print("Loading VAD...")
vad_model, utils = torch.hub.load('snakers4/silero-vad', 'silero_vad')
(get_speech_timestamps, _, *_) = utils

def voice_activity_thread(stop_event: 'threading.Event'):
    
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
        
        nb_chunk_seen += 1# +1 chunk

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
    
stop_event = threading.Event()

app = FastAPI()

# Déplacez le lancement du thread dans un événement de démarrage :
@app.on_event("startup")
def start_pipeline():
    
    vad_thread = threading.Thread(target=voice_activity_thread, args=(stop_event,), daemon=True) # placer coté client
    transcript_thread = threading.Thread(target=transcription_thread, args=(stop_event,), daemon=True)
    
    vad_thread.start()
    transcript_thread.start()
    
    print("[Pipeline] VAD + Transcription threads démarrés")
    
@app.on_event("shutdown")
def stop_pipeline():
    stop_event.set()
    
@app.websocket("/ws_audio")
async def websocket_audio(websocket: WebSocket):
    await websocket.accept()
    print("Client audio connecté")

    # Réception ...
    async def receive_loop():

        total_bytes = 0
        
        while True:
            data = await websocket.receive_bytes() # L'audio doit passer en binaire
            total_bytes += len(data)

            # Reconvertir
            chunk = np.frombuffer(data, dtype=np.float32)
            
            print(f"Reçu {len(data)} bytes (total: {total_bytes})")

            # Envoyer au thread en remplissant transcribe_queue
            try:
                #transcribe_queue.put_nowait(chunk)
                audio_queue.put_nowait(chunk)
                
            except queue.Full:
                print("!! audio_queue pleine, chunk ignoré")
            
    # ... et affiche indépedant niveau tâche, donc 2 loop car display_queue.get est bloquant ...
    async def send_loop():
        loop = asyncio.get_event_loop()
        while True:
            text = await loop.run_in_executor(None, display_queue.get)

            # Renvoyer la réponse au client
            await websocket.send_text(text)

    try:
        await asyncio.gather(receive_loop(), send_loop()) # ... les 2 boucles tournent indéfiniment, asyncio.gather(...) lance les deux coroutines concomitamment sur la même boucle d'event (ce que ne ferait pas un await des 2)
    except Exception as e:
        print(f"Déconnecté: {e}")

# 1.    Démmarer serveur whisper: > ./build/bin/Release/whisper-server.exe -m models/ggml-medium.bin --host 127.0.0.1 --port 808
# 2.    Lancer erveur: > python -m uvicorn serveur_stream_audio:app --reload --port 8000