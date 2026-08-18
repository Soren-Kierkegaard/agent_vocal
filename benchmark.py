import time
import requests
import soundfile as sf
import io
import os
from faster_whisper import WhisperModel
import numpy as np

'''
    Script de Benchmark automatisé pour la comparaison sur plusieurs longueurs, avec plusieurs runs par taille (le premier run est souvent plus lent à cause du warm-up du modèle/GPU, il faut l'exclure ou le signaler séparément) REAL TIME FACTOR = tps de traitement audio / durée total de l'audio:

    Ici on test la pour voir si il y a une réel différence de traitement enter faster_whisper (sur CPU) et et whisper.cpp/Vulkan sur (sur (i)GPU AMD)
'''

WHISPER_SERVER_URL = "http://127.0.0.1:8080/inference"

import os

TEST_FILES = []
for file in os.listdir():
    if file.endswith('.wav') and file.startswith('test'):
        TEST_FILES.append(file)  # à préparer en amont
        
N_RUNS = 6  # pour moyenner, hors 1er run (warm-up) - nombre de run test par taille de fichier

def get_audio_duration(path):
    info = sf.info(path)
    return info.duration

def bench_faster_whisper(model, path):
    audio, sr = sf.read(path)
    start = time.perf_counter()
    segments, _ = model.transcribe(path, language="fr")
    text = " ".join(s.text for s in segments)
    elapsed = time.perf_counter() - start
    return elapsed, text

def bench_whispercpp_server(path):
    with open(path, "rb") as f:
        start = time.perf_counter()
        response = requests.post(
            WHISPER_SERVER_URL,
            files={"file": (path, f, "audio/wav")},
            data={"language": "fr", "response_format": "json"},
        )
        elapsed = time.perf_counter() - start
    return elapsed, response.json().get("text", "")

print("Loading faster-whisper (CPU)...")
fw_model = WhisperModel("medium", device="cpu", compute_type="int8")

results = []
for path in TEST_FILES:
    duration = get_audio_duration(path)
    print(f"\n=== {path} ({duration:.1f}s) ===")

    fw_times, vk_times = [], []
    for i in range(N_RUNS):
        t, text = bench_faster_whisper(fw_model, path)
        if i > 0:  # skip warm-up
            fw_times.append(t)

    for i in range(N_RUNS):
        t, text = bench_whispercpp_server(path)
        if i > 0:
            vk_times.append(t)

    fw_avg = sum(fw_times) / len(fw_times)
    vk_avg = sum(vk_times) / len(vk_times)

    fw_std = np.std(fw_times) # σ = √[Σ(xi - μ)² / N]
    vk_std = np.std(vk_times) 

    print(f"faster-whisper CPU : {fw_avg:.2f}s, écart-type {fw_std:.2f}s, (RTF={fw_avg/duration:.2f})")
    print(f"whisper.cpp Vulkan : {vk_avg:.2f}s, écart-type {vk_std:.2f}s, (RTF={vk_avg/duration:.2f})")
    print(f"Gain : {fw_avg - vk_avg:.2f}s ({(1 - vk_avg/fw_avg)*100:.0f}%)")

    results.append({
        "file": path, "duration": duration,
        "fw_rtf": fw_avg/duration, "vk_rtf": vk_avg/duration
    })