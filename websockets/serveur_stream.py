from fastapi import FastAPI, WebSocket
import queue
import threading
import io
import numpy as np
import requests

import sounddevice as sd
import soundfile as sf

import asyncio

WHISPER_SERVER_URL = "http://127.0.0.1:8080/inference"

samplerate = 16000

transcribe_queue = queue.Queue(maxsize = 10)
display_queue    = queue.Queue(maxsize = 50)

def transcription_thread(stop_event: threading.Event):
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

stop_event = threading.Event()
#transcrip_thread = threading.Thread(target = transcription_thread, args = (stop_event,), daemon = True)

#print("[DEBUG] Thread créé, avant start()", flush=True)
#transcrip_thread.start() # Start thread de Transcription
#print("[DEBUG] Thread lancé avec start()", flush=True)

app = FastAPI()

# Déplacez le lancement du thread dans un événement de démarrage :
@app.on_event("startup")
def start_pipeline():

    transcrip_thread = threading.Thread(target=transcription_thread, args=(stop_event,), daemon=True)
    transcrip_thread.start()
    print("[Pipeline] Transcription threads démarrés")
    
@app.on_event("shutdown")
def stop_pipeline():

    stop_event.set()
    transcrip_thread.join(timeout=5)  # timeout plus généreux pour transcribe_thread car une transcription de plusieurs secondes peut être en cours au moment du Ctrl+C
    
    print(f"Déconnecté: {e}")
    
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
                transcribe_queue.put_nowait(chunk)
            except queue.Full:
                print("⚠️ audio_queue pleine, chunk ignoré")
            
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