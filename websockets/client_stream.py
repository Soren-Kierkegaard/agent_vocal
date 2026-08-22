import asyncio
import websockets
import sounddevice as sd
import numpy as np
import queue
import threading
import torch

# VARS
samplerate = 16000
blocksize = 8000

audio_queue = queue.Queue(maxsize = 20)      # A process coté client
transcribe_queue = queue.Queue(maxsize = 10) # A envoyer -> serveur

MAX_ACCUMULATED_CHUNKS = 100  # ~50sec avant forcer transcription
CONFIDENCE             = 0.5 # (lazzy) seuil de confiance pour VAD pour reconnaitre de la parole 
SILENCE_THRESHOLD      = 8  # Nombre de chunk de silence, la respiratione entre mot est généralement de 1.5s donc 3, c'est un peut juste donc un truc entre 4 et 8 me semble plus pragamatique pour éviter de couper des début de chunk
##############################################################################

##############################################################################
print("Loading VAD...")
vad_model, utils = torch.hub.load('snakers4/silero-vad', 'silero_vad')
(get_speech_timestamps, _, *_) = utils

def voice_activity_thread(stop_event: 'threading.Event'):
    
    '''
        VAD thread: détecte parole, accumule chunks, signale quand transcrire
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

# Lancer le thread VAD
stop_event = threading.Event()
vad_thread = threading.Thread(target=voice_activity_thread, args=(stop_event,), daemon=True)
vad_thread.start()
##############################################################################################

def callback(indata, frames, time_info, status):
    #audio_queue.put(indata.copy().flatten().astype(np.float32).tobytes())
    audio_queue.put(indata.copy().flatten().astype(np.float32))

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
        
        # Envoi et récéption de transcription doivent opéré simultanément
        async def send_audio():
            while True:
                chunk_bytes = await asyncio.get_event_loop().run_in_executor(None, transcribe_queue.get)
                await ws.send(chunk_bytes.tobytes()) # passer bytes à sochet

        async def receive_text():
            while True:
                text = await ws.recv()
                print(f"- {text}")

        await asyncio.gather(send_audio(), receive_text())

asyncio.run(stream_audio())