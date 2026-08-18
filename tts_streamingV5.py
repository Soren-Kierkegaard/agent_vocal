import sounddevice as sd
import numpy as np
import torch
import queue
import threading
import time
from faster_whisper import WhisperModel

'''
Intégration de whisper.cpp + Vulkan pour exploiter iGPU/GPU AMD

Etapes:

On passe du swap "changer une ligne de code" à un vrai changement d'architecture : faster-whisper étant une lib Python qui charge le modèle en mémoire directement, alors que whisper.cpp 
est un binaire C++ à part. 

Le chemin le plus robuste sur Windows, plutôt que de se battre avec des bindings Python compilés à la main (pywhispercpp depuis les sources, avec toute la toolchain MSVC/CMake --- beurk), 
c'est plutôt de faire tourner whisper.cpp en mode serveur HTTP local, et de l'appeler depuis transcription_thread via de simples requêtes HTTP. 
Ça découple proprement le moteur de transcription du reste du pipeline Python — et ça se change facilement plus tard (CPU vs Vulkan vs autre modèle) sans toucher au code du pipeline
'''

#################################################################
# VARS GLOBALES
CONFIDENCE             = 0.5 # (lazzy) seuil de confiance pour VAD pour reconnaitre de la parole 
samplerate             = 16000 # Faster-Whisper est optimisé pour 16 kHz à 48kHz,
blocksize              = 8000
MAX_ACCUMULATED_CHUNKS = 100  # ~50sec avant forcer transcription
SILENCE_THRESHOLD      = 8  # Nombre de chunk de silence, la respiratione entre mot est généralement de 1.5s donc 3, c'est un peut juste - 4 et 8 me semble plus pragamatique pour éviter de couper des début de chunk

#################################################################

# Charger les modèles
print("Loading VAD...")
vad_model, utils = torch.hub.load('snakers4/silero-vad', 'silero_vad')
(get_speech_timestamps, _, *_) = utils

audio_queue = queue.Queue(maxsize=20)
result_queue = queue.Queue(maxsize=50)

transcribe_queue = queue.Queue(maxsize=10)
display_queue = queue.Queue(maxsize=50)

#################################################################
# Appeler par wishper pour remplir audio_queue a chaque signal 
# audio

def callback(indata, frames, time_info, status):
    if status:
        print(f"Audio error: {status}")
    audio_queue.put(indata.copy().flatten().astype(np.float32))

#################################################################
# METRIQUES

def real_time_factor(processingTime, audioLength, decimals=2):

    ''' Real-Time Factor (RTF) is defined as processing-time / length-of-audio. '''

    rtf = (processingTime / audioLength)

    return round(rtf, decimals)
    
#################################################################
import requests
import soundfile as sf
import io

WHISPER_SERVER_URL = "http://127.0.0.1:8080/inference"

def transcription_thread(stop_event: threading.Event):
    print("[Transcription] Started")
    while not stop_event.is_set():
        try:
            audio_to_transcribe = transcribe_queue.get(timeout=1)
        except queue.Empty:
            continue

        buffer = io.BytesIO() # Correction: # whisper-server attend un fichier audio (wav), pas un np.array brut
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
            print(f"⚠️ [Transcription] Erreur serveur whisper.cpp: {e}")

    print("[Transcription] Stopped")
    
def voice_activity_thread(stop_event: 'threading.Event'):
    
    '''
        VAD thread: détecte parole, accumule chunks, signale quand transcrire

        NEw put -> put_nowait, mais comme ce dernier n'est pas bloquand cela veut dire choisir explicitement une politique de dégradation : 
            on abandonne le segment en retard plutôt que de tout figer. C'est un choix de compromis assumé (perte d'un segment vs blocage total), 
            qui correspond apparement à ce que font les vrais systèmes temps réel font — mieux vaut perdre un peu d'info que de tout arrêter.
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
        nb_chunk_seen += 1 # Modif: Autant mettre ça dans un var qu'une structure de liste 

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

# Lancer le thread VAD
stop_event = threading.Event()

vad_thread = threading.Thread(target=voice_activity_thread, args=(stop_event,), daemon=True)
trs_thread = threading.Thread(target=transcription_thread, args=(stop_event,), daemon=True)

vad_thread.start()
trs_thread.start()

# Print device list
#print(sd.query_devices()[1])

# Démarrer le flux audio
stream = sd.InputStream(
    device=1,
    samplerate=samplerate,
    blocksize=blocksize,
    channels=1,
    dtype='float32',
    callback=callback
)
stream.start()
print(f"Microphone started (device={1} - {sd.query_devices()[1]})")

# Main loop
try:
    while True:
        try:
            text = display_queue.get(timeout=1)
            print(text)
        except queue.Empty:
            continue

except KeyboardInterrupt:
    print("\nArrêt...")
    stream.stop()          # 1. on coupe la capture en premier
    stop_event.set()        # 2. on signale l'arrêt aux threads (les threads sortent de leur boucle au prochain timeout
    vad_thread.join(timeout=2)
    trs_thread.join(timeout=5)  # timeout plus généreux pour transcribe_thread car une transcription de plusieurs secondes peut être en cours au moment du Ctrl+C
    print("Arrêt propre terminé.")