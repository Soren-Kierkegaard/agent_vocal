# Avancement

<table>
	<tr>
		<th>Project</th>
		<th>Status</th>
		<th>Completion</th>
		<th>Keywords</th>
	</tr>
	<tr>
		<td>
			Time Series Forecasting with LLMs
		</td>
		<td>
			Under developpment
		</td>
		<td>
			60%
		</td>
		<td>
			<ol>
				<li>Large language model</li>
				<li>Voice Activity Detection</li>
				<li>Whisper</li>			
			</ol>
		</td>
	</tr>
</table>

# Repository Files:
```
├── REAMDE.md
├── websockets
	├── client_stream.py           # Version client du modèle tts_streaming
	└── serveur_stream.py          # Version serveur du modèle tts_streaming
├── tts_streamingV4.py             # Speech To Text avec thread, model wishper local chargé 'medium' 
├── tts_streamingV5.py             # Version optimisé pour le matériel AMD
├── record_audio.py                # Tester audio et créer des fichier de test
├── benchmark.py                   # Comparaison des 2 versions
├── hallucination_filter.json      # Fichier produit par https://github.com/Dadangdut33 en rapport avec l'issue de Whispher https://github.com/ggml-org/whisper.cpp/issues/2660
└── requirements.txt               #
```

# Quelques Termes

## VAD (Détection d'Activité Vocale)

C'est une technique de traitement du signal audio servant à distinguer les segments contenant de la parole, du silence, du bruit de fond et tout autres sons ne correspondant pas à un énoncé verbal.

## Speech-To-Text

Technique de reconnaissance vocal incluant le maintenant connu modèle WHISPER de OpenIA, permettant la transcription d'un contenu audio en son équivalent textuel.

# Pipeline

<img width="912" height="676" alt="image" src="https://github.com/user-attachments/assets/c2a6457c-8bc1-40fe-9216-aa8f2cd2e0ac" />

# Installation de whishper.cpp + Vulkan

BUT & Contexte: 
Je ne dispose de matériel Nvdia me permettant d'utiliser directement la techno CUDA de plus, je suis sur une version iGPU d'une carte graphique AMD

En cherchant, j'ai trouvé qu'il est possible d'Améliorer la vitesse de transcription par l'utilisation du SDK Vulkan + whisper.cpp.

`faster-whisper` est une lib Python qui charge le modèle en mémoire directement, alors que whisper.cpp est un binaire C++ à part. 
Le chemin le plus robuste sur Windows, plutôt que de se battre avec des bindings Python compilés à la main (... :( ), c'est de faire tourner whisper.cpp en mode serveur HTTP local, 
et de l'appeler depuis mon `transcription_thread` via de simples requêtes HTTP. 
Ça découple proprement le moteur de transcription du reste du pipeline Python — et ça se change facilement plus tard (CPU vs Vulkan vs autre modèle) sans toucher au code du pipeline.

## Étape 1 — Prérequis
* Vulkan SDK : télécharge et installe depuis vulkan.lunarg.com (nécessaire pour compiler le backend Vulkan)
* CMake (≥3.20) et Visual Studio 2022 (avec le workload "Développement Desktop en C++", pour avoir MSVC)
* Vérifie que ton driver GPU AMD est à jour (Adrenalin), c'est lui qui expose l'API Vulkan à l'OS

## Étape 2 — Cloner et compiler whisper.cpp avec Vulkan

```bash
git clone https://github.com/ggml-org/whisper.cpp
cd whisper.cpp

cmake -B build -DGGML_VULKAN=1
cmake --build build -j --config Release
```

Si la compilation réussit, vous devez avoir dans build/bin/Release/ (ou équivalent selon la version) des exécutables dont `whisper-cli.exe` et `whisper-server.exe`.

## Étape 3 — Récupérer un modèle au format GGML

whisper.cpp n'utilise pas les mêmes poids que faster-whisper (format CTranslate2), il faut le format GGML :

```bash
sh ./models/download-ggml-model.sh medium
```

(sous Windows sans sh, utilise Git Bash, ou téléchargez directement le fichier .bin correspondant depuis le repo Hugging Face ggerganov/whisper.cpp)

## Étape 4 — Test CLI simple, pour valider que Vulkan est bien utilisé
```bash
./build/bin/Release/whisper-cli.exe -m models/ggml-medium.bin -f test_capture.wav
```

Regarde la sortie console au démarrage : elle doit lister un device Vulkan détecté (votre iGPU AMD) plutôt que de tomber en fallback CPU. 

## Étape 5 — Lancer le serveur HTTP
```bash
./build/bin/Release/whisper-server.exe -m models/ggml-medium.bin --host 127.0.0.1 --port 8080
```

Ça expose une API HTTP locale (par défaut sur /inference) que le pipeline Python va appeler.

## Étape 6 — Adapter transcription_thread pour appeler le serveur
```python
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
            print(f"⚠️ [Transcription] Erreur serveur whisper.cpp: {e}")

    print("[Transcription] Stopped")
```

## TEST

<table>
	<tr>
		<th>Audio length</th>
		<th>faster-whisper CPU</th>
		<th>whisper.cpp Vulkan</th>
		<th>Gain</th>
	</tr>
	<tr>
		<td>
			10 secs
		</td>
		<td>
			<ol>
				<li>Mean time: 15,72s</li>
				<li>Std: 0.30s</li>
				<li>RTF: 1.57</li>				
			</ol>
		</td>
		<td>
			<ol>
				<li>Mean time: 3.44s</li>
				<li>Std: 0.02s</li>
				<li>RTF: 0.34</li>				
			</ol>
		</td>
		<td>
			12.28s (78%)
		</td>
	</tr>
	<tr>
		<td>
			20 secs
		</td>
		<td>
			<ol>
				<li>Mean time: 13.20s</li>
				<li>Std: 0.16s</li>
				<li>RTF: 0.66</li>				
			</ol>
		</td>
		<td>
			<ol>
				<li>Mean time: 5.69s</li>
				<li>Std: 0.07s</li>
				<li>RTF: 0.28</li>				
			</ol>
		</td>
		<td>
			7.51s (57%)
		</td>
	</tr>
	<tr>
		<td>
			30 secs
		</td>
		<td>
			<ol>
				<li>Mean time: 21.05s</li>
				<li>Std: 0.32s</li>
				<li>RTF: 0.70</li>				
			</ol>
		</td>
		<td>
			<ol>
				<li>Mean time: 8.70s</li>
				<li>Std: 0.09s</li>
				<li>RTF: 0.29</li>				
			</ol>
		</td>
		<td>
			7.51s (57%)
		</td>
	</tr>
	<tr>
		<td>
			40 secs
		</td>
		<td>
			<ol>
				<li>Mean time: 17.13s</li>
				<li>Std: 0.21s</li>
				<li>RTF: 0.43</li>				
			</ol>
		</td>
		<td>
			<ol>
				<li>Mean time: 7.86s</li>
				<li>Std: 0.08s</li>
				<li>RTF: 0.20</li>				
			</ol>
		</td>
		<td>
			9.26 (54%)
		</td>
	</tr>
	<tr>
		<td>
			50 secs
		</td>
		<td>
			<ol>
				<li>Mean time: 22.92s</li>
				<li>Std: 0.29s</li>
				<li>RTF: 0.46</li>				
			</ol>
		</td>
		<td>
			<ol>
				<li>Mean time: 11.07s</li>
				<li>Std: 0.08s</li>
				<li>RTF: 0.22</li>				
			</ol>
		</td>
		<td>
			11.85s (52%)
		</td>
	</tr>
</table>

Sur 2 runs moyennés par taille (après exclusion du warm-up), on constate un saut de 10s→20s sur le CPU. L'échantillon étant faible cela pourrait être en partie du bruit de mesure (charge système fluctuante, throttling thermique de l'iGPU intégré qui partage son enveloppe thermique avec le CPU

Observation: 

- les écarts-types sont faibles (0.02s à 0.32s, donc 1-2% de la moyenne). Ça veut dire que le saut de RTF entre 10s (1.57) et 20s (0.66) n'est pas du bruit de mesure 
- **la mesure est stable et reproductible**. 
- La variation vient du contenu audio lui-même (proportion de silence, densité de parole, complexité linguistique du segment), pas d'instabilité système.

Le chiffre qui compte le plus reste celui sur test_10s (proche de la taille réelle de mes segments VAD) : RTF 1.57 → 0.34, soit le passage d'un pipeline qui accumule du retard en continu à un pipeline confortablement sous la barre du temps réel.

# Modèle client/serveur via Websocket

<img width="762" height="342" alt="image" src="https://github.com/user-attachments/assets/c67f96af-3b70-4783-a544-b783c797f19d" />


## Client + VAD / Serveur + Transcript
Mon approche est l'économie de la bande passante pour un flux de 16kHz, mono, float32 = 16000 × 4 octets = 64 KB/s, soit environ 500 Kbps. Sur une connexion normale (fibre, 4G/5G correcte), c'est loin d'être énorme. Cependant si l'utilisateur reste silencieux ne serais-ce que 80% du temps, (cas réaliste dans une conversation), on gaspille effectivement 80% de cette bande passante pour rien. Sur du edge/mobile avec un forfait data limité, ou à grande échelle (des milliers d'utilisateurs simultanés côté serveur), ce n'est plus négligeable — cela devient un vrai coût, réseau et infra.
