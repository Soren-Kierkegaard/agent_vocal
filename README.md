# Avancement

<table>
	<tr>
		<th>Project</th>
		<th>Status</th>
		<th>Completion</th>
		<th>Keywords</th>
		<th>Next ?</th>
	</tr>
	<tr>
		<td>
			Voice activity Detection and Transcription APP with LLM 
		</td>
		<td>
			Under developpment
		</td>
		<td>
			90%
		</td>
		<td>
			<ol>
				<li>Large language model</li>
				<li>Voice Activity Detection</li>
				<li>Whisper</li>			
			</ol>
		</td>
		<td>
			<ol>
				<li>Test ngrok [DONE]</li>
				<li>Gestion de Session [DONE]</li>	
				<li>Ajouter chat de dialogue (et gestion de fichier)</li>	
			</ol>
		</td>
	</tr>
</table>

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

## Client + VAD / Serveur + Transcript
Ma première approche a été l'économie de la bande passante pour un flux de 16kHz, mono, float32 = 16000 × 4 octets = 64 KB/s, soit environ 500 Kbps. Sur une connexion normale (fibre, 4G/5G correcte), c'est loin d'être énorme. 
Cependant si l'utilisateur reste silencieux ne serais-ce que 80% du temps, (cas réaliste dans une conversation), on gaspille effectivement 80% de cette bande passante pour rien. 
Sur du edge/mobile avec un forfait data limité, ou à grande échelle (des milliers d'utilisateurs simultanés côté serveur), ce n'est plus négligeable — cela devient un vrai coût, réseau et infra.

**Donc mon intuition "ne pas envoyer du silence en continu" semble fondée économiquement, pas juste par prudence.**

## Limitation (Credit to @MelPaume, see Issues section)
  
  En revanche cela pose un problème de lenteur le VAD côté client introduit un délai avant l'envoi lui-même : le client doit accumuler assez d'échantillons pour que le VAD ait confiance dans sa décision "c'est de la parole", avant de commencer à transmettre. 
  On ajoute donc une latence de détection locale en amont, qui vient s'additionner à toute latence réseau et serveur en aval. Alors que dans une approche d'architecture Serveur + VAD, le premier octet audio part immédiatement au moment ou on parles (silence compris), sans attendre de décision — le VAD travaille en parallèle du transit réseau, pas avant.

* Pourquoi cette division du travail a du sens ?

C'est une question de où sont les contraintes de chaque partie :

- Le client a des contraintes de bande passante et de batterie/CPU (mobile notamment) → intérêt à filtrer le silence évident
- Le serveur a des contraintes de précision et de logique métier → intérêt à garder le contrôle fin sur les décisions qui affectent la qualité de transcription

Dans les fait, dans une optique de service, on aurait en effet tendance a vouloir déplacer la charge de calcule -> le serveur (ce qui a du sens si l'utilisateur a un appareil ordit/téléphone de faible capacité).
Payant aunsi le coût du silence sur la bande passante pour la précision.

* Compromis possible (Credits to @MelPaume for the suggestion)
  - **VAD Client mais avec un filtre léger basé sur l'énergie du signal type détéction par amplitude (voir proposition `client_light.py`)**
  - **VAD Serveur lourd qui décide précisément où couper les segments pour la transcription — parce que c'est lui qui a la puissance de calcul (`serveur_vad_transcript.py`)**
  
```
Client (léger)              Serveur (puissant)
──────────────────────      ─────────────────────────
RMS simple                  Silero VAD + Whisper
(économie bande)            (décision réelle)
    ↓                            ↓
Ne pas envoyer              Segment précis
silence > 3s                Transcription
    ↓                            ↓
Économise ─────────→ Envoie ──────→ Traite
bande passante       chunks utiles   avec qualité
``` 

# Modèle client/serveur via WebRTC

## Websocket vs WebTRC

WebSocket, c'est un tuyau générique bidirectionnel — il transporte n'importe quoi (texte, bytes bruts), sans rien savoir du contenu. 
Toute la logique audio (filtrage RMS, buffering, gestion des pertes) est codée à la main, parce que WebSocket ne sait rien de l'audio.
Il repose principalement sur TCP - Protocole - conçu pour fournir un transfert de données fiable sur un réseau peu fiable. 

WebRTC, c'est un ensemble de protocoles spécifiquement conçus pour le temps réel audio/vidéo, nativement intégré aux navigateurs. Contrairement à Websocket qui transporte l'info via TCP
WebRTC utilise UDP comme couche de transport, un protocol qui (comme on le sait)  ne garantit ni l'ordre ni la livraison mais qui exactement le compromis qu'on veut pour du live.

TCP se concentre principalement sur la fiabilité du transfert de données. Sa stratégie principale est de retransmettre les données en cas de perte de paquets jusqu'à ce que le récepteur 
reconnaisse enfin les données. Un mécanisme de temporisation est utilisé pour détecter les paquets perdus et déclencher la retransmission du paquet en fonction de règles de retransmission.
Si cela se produit de manière répétée, les délais d’attente s’additionnent et le temps de retransmission augmente de manière exponentielle (recul exponentiel algorithm). 
Ainsi, un seul paquet non reconnu bloquera l’ensemble du transfert de données pendant une longue période. Cela entraîne le stockage de plusieurs segments de données ultérieurs dans
le tampon d'entrée, que le récepteur ne peut pas transmettre à l'application.

Pour ce cas d'usage mieux vaut un micro-trou dans l'audio qu'un blocage de tout le flux en somme.

Autre avantage, le navigateur applique nativement certain chose codé main: 


 * Normalisation du volume automatique (Automatic Gain Control), ce qui règle directement la fluctuation que l'on pouvait observer avec ton seuil RMS statique
 * Echo cancellation — annule l'écho si le son sort par des haut-parleurs
 * Noise suppression — réduit le bruit de fond

 => C'est-à-dire que le filtrage grossier codé à la main (calibration RMS, hangover, pré-buffer) est en grande partie déjà géré nativement par le navigateur en WebRTC. La couche "nettoyage du signal brut" devient donc la responsabilité du navigateur plutôt que la mienne.


WebRTC ne sait pas comment deux machines se trouvent tout seul — il a besoin d'un canal séparé pour échanger les informations de connexion (offre/réponse SDP, candidats ICE) avant que le flux audio 
lui-même ne démarre. Ce canal de signaling, ce n'est pas WebRTC — n'importe quel mécanisme fait l'affaire (HTTP classique, WebSocket, même un simple copier-coller). 
Mon approche utilise une route HTTP toute simple.

Le flux : le client génère une offre SDP (ses capacités : codecs supportés, candidats réseau), l'envoie au serveur via HTTP, le serveur répond avec sa réponse SDP. Une fois cet échange fait, WebRTC prend le relais tout seul pour la négociation ICE et l'établissement du flux audio.

## Note

WebRTC étant plus complexe à mettre en place que WebSocket (négociation ICE/SDP, gestion des NAT), et plus dur à débugger (UDP, pas de simple print sur chaque paquet comme avec WebSocket). 

Comme le vrai bénéfice de WebRTC se voit à l'échelle (beaucoup d'utilisateurs, réseaux hétérogènes, mobilité) et afin de simuler le plus possible un contexte réel tout en restant sur une projet 
et une architecture modeste - cette partie utilisera **Ngrok** (https://ngrok.com) qui permet d'expose un serveur local derrière une URL publique temporaire, ce qui permet de tester une vraie traversée NAT/Internet 
au lieu d'un localhost où client et serveur sont sur la même machine (donc ICE trouve la route la plus triviale possible, sans jamais tester STUN/TURN pour de vrai).

**Le gain principal est surtout pédagogique et démonstratif a ce niveau.**

## Changements

### Côté Serveur


```python

resampler = av.AudioResampler(format="s16", layout="mono", rate=16000) # Cet objet convertit une AudioFrame d'un format/taux vers un autre — ici de 48000 Hz vers 16000 Hz, en gardant mono et le format s16

TARGET_CHUNK_SAMPLES = 8000  # ~500ms à 16kHz
             
			 
async def process_audio(track):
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
                try:
                    audio_queue.put_nowait(full_chunk)
                except queue.Full:
                    print("/!\ audio_queue pleine, chunk ignoré")

                accumulation_buffer = []
                accumulated_samples = 0
```

* Re-echantilloner: 
	- A cause de WebRTC `aiortc` délivre des frames selon sa cadence standard de 20ms (`blocksize=960` à 48kHz côté client). Avec `sounddivce` et un blockzise=8000 à 16kHz -> un chunk toutes les 500ms soit 2 appels/seconde à  `audio_queue.put()`. /
	
* Re-agréger les trames:
	En plus re-echantilloner les trame côté serveur il faut aussi re-agrèger les trames pour éviter de saturer le thread VAD, car après resampling à 16kHz, ça donne des chunks /
	de 320 échantillons, mais surtout toutes les 20ms — soit 50 appels/seconde à `audio_queue.put_nowait()` /
	Le souci n'est pas la quantité totale de données (le débit audio reste le même en octets/seconde), c'est le coût fixe par appel. Chaque appel à get_speech_timestamps(chunk, vad_model, ...) /
	a un coût incompressible indépendant de la taille du chunk : conversion en tensor PyTorch, appel du modèle, overhead Python, et j'en passe. /
	Avec des chunks 25x plus petits mais 25x plus fréquents, ce coût fixe est payé 25x plus souvent — le thread VAD ne traite plus assez vite en proportion, même si le volume audio réel est identique. 
	C'est un effet classique de traitement par lots trop petits : plus on fragmente, plus l'overhead fixe domine par rapport au travail utile.

* Normalisation /32768.0 : 
	Le VAD Silero et Whisper attendent des échantillons en float32 normalisés entre -1 et 1 (convention audio standard), alors que `to_ndarray()` sur une frame `s16` donne des entiers entre -32768 et 32767. 
	Sans cette division, l'amplitude serait 32768x trop grande, ce qui casserait complètement le VAD (qui interpréterait tout comme "signal saturé").
	
	
### La limite des 20ms de WebRTC/OPUS, un paramètre réglable ?

J'ai cherchais a savoir si il était possible de paramétrer la valeur de la cadence. Mais d'après les sources que j'ai trouvé que c'est hardcodé au sein même de la lib.
Pour une frame de 20ms, ce sont les points d'équilibre bitrate/qualité les plus documentés et testés pour Opus, et le mode hybride (utilisé pour la voix à large bande) ne supporte que 
des tailles de frame de 10 ou 20ms — 20ms est le standard de facto de l'écosystème WebRTC, pas une limite technique absolue d'Opus (qui accepte en théorie 2.5 à 60ms), mais 
un choix de convention largement répandu. 
(https://github.com/discord-jda/JDA/issues/1890) - (https://datatracker.ietf.org/doc/html/rfc6716)

Changer cette cadence nécessiterait de modifier directement le code source d'aiortc (le fichier opus.py de la lib elle-même) - Le point essentiel semble que le gain serait de toute façon marginal 
puisque le vrai goulot n'est pas là. Le fix qu'on a mis en place plus haut (mettre en place un buffer d'agrégation à 500ms côté serveur, après réception) est la meilleur réponse à cette contrainte
plutôt que de lutter contre la cadence réseau imposée par WebRTC/Opus ... 

## Côté Client

### MediaStreamTrack — l'interface pour WebRTC

`aiortc` (comme tout WebRTC) ne comprend pas nativement sounddevice ou n'importe quelle source audio arbitraire — il attend un objet qui respecte une interface précise : une classe avec un attribut 
kind ("audio" ou "video") et une méthode `async def recv()` qui, à chaque appel, retourne une frame audio prête à l'emploi. 
C'est un pattern adaptateur : on ne changes pas sounddevice, on écrit juste une petite classe qui fait le pont entre "ce que sounddevice produit" et "ce que aiortc attend de lire".

```python
class MicrophoneTrack(MediaStreamTrack):
    kind = "audio"
```

Ces deux lignes déclarent : "je suis une source audio". `aiortc` interroge kind pour savoir comment router ce flux (audio vs vidéo).

```python
async def recv(self):
    data = await self._queue.get()
    frame = AudioFrame(...)
    ...
    return frame
```

`aiortc` appelle `recv()` en boucle, en interne, à un rythme régulier (~toutes les 20ms, la cadence standard WebRTC) — c'est lui qui pilote le rythme. Chaque appel doit retourner la frame suivante, 
sinon aiortc attend (await self._queue.get() bloque jusqu'à ce qu'une donnée soit disponible.

C'est pour ça qu'il y a un pont thread → async dans ce code : sounddevice capture le micro dans son propre thread (le callback), et remplit une asyncio.Queue via put_nowait 
(non-bloquant, donc appelable depuis un thread externe sans souci) ; côté recv(), qui lui tourne dans la boucle asyncio d'aiortc, on lit cette même queue avec await. 
Les deux mondes (thread sounddevice, boucle async aiortc) communiquent uniquement via cette queue partagée.

### Limitation

Cette première version ne gère pas les connexions multiple proprement, les ressources Queues et Thread sont partagé ansi que les modèles eux-mêmes (whisper_model, vad_model).

Pour corriger cela nous avons aussi écrit une version avec gestion de Session.

## WebTRC avec gestion de Session.

Comme pour la version WebRTC sans Session le projet utilise **Ngrok** qui permet d'expose un serveur local derrière une URL publique temporaire, ce qui permet de tester une vraie traversée NAT/Internet 
au lieu d'un localhost où client et serveur sont sur la même machine (donc ICE trouve la route la plus triviale possible, sans jamais tester STUN/TURN pour de vrai).

En résumer, cela nous permet de tester:

 - Le ICE (Interactive Connectivity Establishment) en conditions réelles : voir dans les logs aiortc quels candidats sont réellement utilisés (IP locale vs publique vs relais).
 - Plusieurs clients simultanés : Test de scalabilité.
 - Jitter réel : contrairement à localhost où le réseau est quasi parfait, une vraie connexion Internet (même bonne) introduira du jitter mesurable, l'occasion de vérifier concrètement que notre jitter buffer fait son travail.
 
Nous introduisons une classe Session afin de remplacer les Queues et thread globaux chaque connexion obtient son propre jeu complet et isolé des autres.
```python
 class Session:

    '''
        Au lieu de queues et threads globaux, chaque connexion obtient son propre jeu complet et isolé des autres, 
        avec un cycle de vie propre (création à la connexion, nettoyage à la déconnexion).
    '''
    
    def __init__(self, session_id):
        
        self.id = session_id
        self.audio_queue      = queue.Queue(maxsize=20)
        self.transcribe_queue = queue.Queue(maxsize=10)
        self.display_queue    = queue.Queue(maxsize=50)
        self.stop_event = threading.Event()

        self.vad_thread = threading.Thread(
            target=voice_activity_thread,
            args=(self.stop_event, self.audio_queue, self.transcribe_queue),
            daemon=True)
        
        self.transcription_thread = threading.Thread(
            target=transcription_thread,
            args=(self.stop_event, self.transcribe_queue, self.display_queue),
            daemon=True)
        
        self.vad_thread.start()
        self.transcription_thread.start()
        print(f"[Session {session_id[:8]}] Threads démarrés")

    def stop(self):
        self.stop_event.set()
        self.vad_thread.join(timeout=2)
        self.transcription_thread.join(timeout=5)
        print(f"[Session {self.id[:8]}] Threads arrêtés")
```
 
Et ajoutons une variable globale de gestion de session.

```python
sessions: dict[str, Session] = {}
```

Cela engendre quelques modification au niveau des fonctions `voice_activity_thread` et `transcription_thread` qui prennent désormais des params `Queue.queue`.

### Limitation(s) & amélioration(s)

Comme mentionné plus haut les modèles eux-mêmes (whisper_model, vad_model) restent globaux et partagés entre toutes les sessions seuls les threads et les queues sont dupliqués par session. 

C'est un compromis volontaire: Pour des question de ressource personnel charger un modèle Whisper par client (plusieurs centaines de Mo à quelques Go en mémoire selon la taille) ne scalerait pas du tout.

J'ai bien conscience que le vrai enjeu de production à ce niveau serait un pool de workers partageant un nombre limité d'instances de modèle entre toutes les sessions actives (plutôt que 1 thread dédié par session, potentiellement des dizaines simultanées).
C'est une piste d'amélioration mais **ne disposant pas pour l'instant de ressources matériel suffisante** c'est une piste pour .... plus tard.
