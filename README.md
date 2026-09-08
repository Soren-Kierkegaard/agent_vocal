# Repository Files:
```
├── REAMDE.md
├── websockets
	├── client_VAD.py              # Client avec modèle VAD silero
	├── serveur_Transcript.py      # Serveur avec modèle de transcription
	├── client_lite.py             # Version client avec un VAD légé basé sur l'énergie (lite)
	└── serveur_vad_transcript.py  # Version serveur VAD Silero + Transcription (heavy)
├── tts_streamingV4.py             # Speech To Text avec thread, model wishper local chargé 'medium' 
├── tts_streamingV5.py             # Version optimisé pour le matériel AMD
├── record_audio.py                # Tester audio et créer des fichier de test
├── benchmark.py                   # Comparaison des 2 versions
├── hallucination_filter.json      # Fichier produit par https://github.com/Dadangdut33 en rapport avec l'issue de Whispher https://github.com/ggml-org/whisper.cpp/issues/2660
└── requirements.txt               #
```
