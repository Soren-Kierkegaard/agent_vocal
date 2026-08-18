import sounddevice as sd
import soundfile as sf
import time

'''
    Simple script pour tester le micro et créer des fichier audio par taille pour le benchmark
'''

samplerate=16000
duration = 10  # secondes

for i in range(1, 6):
    
    print(f"START enregistrement {duration * i}sec")
    recording = sd.rec(int((duration * i) * samplerate), samplerate=samplerate, channels=1, device=1)
    sd.wait()
    sf.write(f"test_{duration * i}s.wav", recording, samplerate)
    
    print(f"END enregistrement")
