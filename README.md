# Hand2Ear · ASL English demo

La démonstration prépare jusqu’à vingt signes isolés d’ASL : **hello, thank you, yes, no, help, please, sorry, water, food, eat, drink, home, family, friend, good, bad, love, stop, go, come**. Les nouveaux signes sont retenus seulement si ASL Citizen contient assez de signataires dans chaque partition ; la préparation affiche la liste effectivement retenue. L’application affiche l’anglais et peut traduire la glose en darija, puis la lire automatiquement. Une suite de signes reconnus n’est pas une traduction fiable de phrases continues.

## Ajouter la traduction anglais → darija

Si le modèle ASL est déjà entraîné, **ne lancez pas `cleanup.cmd`** : ces commandes conservent les vidéos et le modèle ASL existants. Démarrez Docker Desktop, puis dans CMD :

```bat
git pull --ff-only origin main
darija.cmd prepare
darija.cmd train
darija.cmd evaluate
DarijaSign.cmd
```

`prepare` télécharge le corpus de phrases [DODa](https://github.com/darija-open-dataset/dataset), dont la licence CC BY-NC 4.0 exige l’attribution et limite l’usage au non-commercial, puis construit les partitions sans doublons entre elles. `train` entraîne sur la RTX 4060 un Transformer encodeur–décodeur Keras, avec SentencePiece, à partir des textes d’entraînement seulement. Le meilleur checkpoint est choisi sur la perte de validation. Les modèles et données sont enregistrés séparément du modèle ASL. L’entraînement peut être long ; ajuster le lot avec `darija.cmd train --batch 16` en cas de mémoire GPU insuffisante.

`evaluate` calcule BLEU et chrF sur **200 phrases de test** par défaut et enregistre les exemples et résultats dans `artifacts/metrics/darija` ; utiliser `darija.cmd evaluate --limit 0` pour tout le test. Vérifier aussi manuellement les traductions : l’exactitude du modèle n’est pas garantie. Pour tester une phrase : `darija.cmd translate "How are you?"`.

Dans l’application, choisir **Darija**, puis **Video** ou **Camera** et activer **Speak each recognized translation automatically**. L’audio automatique et le bouton **Écouter** utilisent ElevenLabs. Placer la clé dans `ELEVENLABS_API_KEY` du fichier local `.env`, puis redémarrer `DarijaSign.cmd`. La voix est désactivée sans clé. Vérifier la prononciation de la darija avec la voix choisie.

Avant l’entraînement du Transformer, les gloses ASL listées ci-dessus ont une traduction de démonstration par dictionnaire, explicitement indiquée dans l’interface. Ce n’est pas le modèle NLP. Une fois entraîné, le modèle Keras est chargé automatiquement et remplace ce comportement lorsque sa sortie est exploitable ; si le modèle ne fonctionne pas, le dictionnaire sert de secours pour ces mots uniquement. Le modèle de reconnaissance ASL reste expérimental et peut rejeter ou mal reconnaître un signe.

## 1. Réinitialiser l’ancien environnement sur Windows

Dans CMD, depuis le dépôt mis à jour, lancez :

```bat
git pull --ff-only origin main
cleanup.cmd
```

**Cette commande supprime définitivement** les fichiers des dossiers `data` et `artifacts` (données, entraînements et modèles), les environnements du projet, les fichiers `.env` avec leurs clés, les dépendances Node, ainsi que les conteneurs, images locales et volume de base de données du projet Docker `darijasign`. Démarrez Docker Desktop avant de l’exécuter. Le code, Git, `.env.example` et les fichiers `.gitkeep` restent en place. Les autres projets Docker et le cache de compilation Docker partagé ne sont pas supprimés.

Si Docker Desktop ne démarre pas, le fermer complètement puis utiliser `cleanup.cmd --local-only` pour supprimer immédiatement les fichiers locaux indiqués ci-dessus. Les conteneurs, images et volumes Docker restent alors présents. Après redémarrage de Docker Desktop, lancer `cleanup.cmd` pour les supprimer aussi, **avant** de préparer ou d’entraîner le nouveau modèle.

## 2. Préparer et entraîner la démo ASL

Cette version sélectionne jusqu’à vingt signes dans [ASL Citizen de Microsoft Research](https://www.microsoft.com/en-us/research/project/asl-citizen/), sans télécharger l’archive complète de 42,8 Go. Les vidéos supplémentaires demandent plus d’espace disque et un nouvel entraînement. Les vidéos des cinq signes précédents sont réutilisées si elles sont déjà présentes et intactes. Les partitions officielles séparent les participants d’entraînement, de validation et de test.

La [licence ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/) permet uniquement la recherche non commerciale et interdit la redistribution des données. Après l’avoir lue et acceptée, exécuter chaque commande depuis CMD à la racine du dépôt :

```bat
pipeline.cmd prepare-asl --accept-research-license
pipeline.cmd weights
pipeline.cmd train-asl
pipeline.cmd evaluate-asl
pipeline.cmd sample-asl
DarijaSign.cmd
```

Le modèle MobileNetV2–LSTM est entraîné sur la RTX 4060 locale. L’ancien modèle à cinq signes reste sur le disque mais ne connaît pas les nouveaux mots : `train-asl` crée un nouveau modèle pour le nouveau manifeste. Aucun modèle entraîné n’est fourni avec le code. `evaluate-asl` mesure le résultat sur des personnes absentes de l’entraînement, et `sample-asl` indique un fichier de test par signe retenu avec son mot attendu. Dans l’application, choisir **Video** et ces fichiers avant d’essayer la caméra : cela permet de distinguer une erreur du modèle d’une différence entre les vidéos d’entraînement et la webcam. Le modèle temporel a besoin de plusieurs images et ne prédit pas à partir d’une seule photo. Si la connexion à Microsoft ou le DNS est interrompu pendant la préparation, attendre le retour du réseau et relancer `pipeline.cmd prepare-asl --accept-research-license` : les vidéos déjà téléchargées et vérifiées sont réutilisées. Attendre la ligne `Words:` avant de lancer `train-asl`.

Le score de confiance est estimé sur un petit ensemble de validation ; les résultats sur de nouvelles personnes et le rejet de signes inconnus ne sont pas garantis. Un modèle ASL dont l’exactitude brute de validation est inférieure à 50 %, ou qui accepte moins de cinq vidéos avec une précision d’au moins 70 %, reste enregistré mais n’est pas activé dans l’application. Un modèle à plus de cinq signes attend aussi `evaluate-asl` avant d’être proposé en direct ; une exactitude globale de test inférieure à 50 % l’écarte. Si `train-asl` affiche « validation is too weak », lancer `pipeline.cmd train-asl-landmarks`, puis `pipeline.cmd evaluate-asl` seulement si cette alternative réussit. L’audio du navigateur dépend des voix et réglages du système. ElevenLabs reste facultatif ; sa clé doit être recréée dans `.env` si souhaité après la réinitialisation.

Un modèle ASL déjà évalué mais sous le seuil de 50 % peut maintenant être essayé volontairement depuis **Use experimental 17-sign ASL model** dans la page de traduction. Le bouton affiche son exactitude sur les vidéos de test ; il ne modifie pas la sélection automatique. Il fonctionne avec la caméra ou l'onglet **Video**, et les prédictions peuvent être erronées ou rejetées. Le modèle doit être présent dans `artifacts/models/studio` avec son rapport `metrics.json` et avoir passé la validation avant d'apparaître. Cliquez sur **Stop experimental ASL model** pour revenir à la sélection automatique.

Si les signes sont mal reconnus ou rejetés, `pipeline.cmd diagnose-asl` affiche les refus et les confusions entre signes sur la partition de validation : détection de main, seuil de confiance et exactitude brute. Il ne modifie ni le modèle, ni le seuil, ni les vidéos de test.

Pour essayer une alternative légère quand le CNN–LSTM généralise mal, exécuter `pipeline.cmd train-asl-landmarks`. Elle extrait les points de main et de corps, puis ajuste une régression logistique sur les seules vidéos d’entraînement. La version actuelle compare la séquence complète et des résumés temporels à quatre ou huit étapes, ainsi que plusieurs forces de régularisation, par validation croisée séparant les signataires de la partition d’entraînement. La partition de validation cherche ensuite un seuil qui accepte au moins dix vidéos avec 70 % de précision ; l’exactitude brute doit aussi atteindre 50 %. Les vidéos de test ne servent pas à choisir ces paramètres. Les points extraits de la partition d’entraînement et de validation sont mis en cache dans `data/raw/asl-citizen` pour les essais suivants ; aucune vidéo de test n’y figure. Le nouvel artefact est séparé et l’ancien modèle reste intact. Si aucune configuration n’améliore la validation croisée ou si la validation est trop faible, le nouveau modèle n’est pas activé. En cas de succès, `pipeline.cmd evaluate-asl` mesure le modèle sur les personnes de test. Comme le même jeu de test a déjà servi au diagnostic du modèle précédent, ce résultat est un contrôle de progression, pas une nouvelle estimation indépendante. Relancer ensuite `DarijaSign.cmd` pour reconstruire le serveur avec la prise en charge du nouveau modèle. Les scores et le rejet des signes inconnus restent insuffisamment validés avec cette petite démonstration.

### Ajouter des exemples de votre webcam

Ouvrez **Live sign recognition**, démarrez la caméra, puis dépliez **Improve recognition with my camera**. Choisissez le mot que vous allez signer, enregistrez un clip de 3,5 secondes, vérifiez la vidéo et cliquez sur **Save labeled clip**. Faites au moins cinq clips au total et au moins trois pour chaque mot choisi. Plusieurs positions et éclairages aident à couvrir votre usage réel. Les clips sont stockés uniquement dans `data/raw/asl-citizen/personal` sur votre ordinateur ; ils ne sont pas transmis à un service externe.

Fermez ensuite l'application et lancez ces commandes, une ligne à la fois, dans CMD à la racine du dépôt :

```bat
pipeline.cmd train-asl-personal
pipeline.cmd evaluate-asl-personal
DarijaSign.cmd
```

Le nouvel entraînement ajoute ces clips uniquement à la partition d'entraînement et conserve les partitions officielles de validation et de test. Le modèle personnalisé et son rapport sont distincts de l'ancien modèle. Le score précédent de 40,6 % sur les vidéos de test est la référence ; l'application n'active le nouveau modèle que si la validation réussit et si l'exactitude sur ces vidéos atteint au moins 50 %. Ces mêmes vidéos de test ont déjà été consultées pendant le développement : leur score mesure la progression, pas la précision garantie sur votre webcam. Une validation sur de nouvelles personnes et sur les clips de votre caméra enregistrés séparément reste nécessaire pour estimer cette précision.

---

## Documentation historique DarijaSign

**Traduction en direct** est la seule page de l’application Docker. La reconnaissance de signes marocains isolés et la traduction vers la darija, le français ou l’anglais utilisent les modèles Keras locaux. La synthèse vocale ElevenLabs est facultative. La vidéo reste sur la machine.

## Démarrage sur Windows avec Docker Desktop et WSL 2

Depuis le dossier du dépôt, dans l’invite de commandes Windows, arrêter l’ancienne session avec Ctrl+C et mettre à jour le projet.

```bat
git pull --ff-only origin main
if not exist .env copy .env.example .env
notepad .env
```

Pour activer **Écouter**, créer une [clé ElevenLabs](https://elevenlabs.io/app/developers/api-keys) autorisée pour la synthèse vocale et la placer après `ELEVENLABS_API_KEY=`. Enregistrer et fermer le fichier. La clé reste sur le serveur local. Conserver `ELEVENLABS_VOICE_ID=` vide pour utiliser les voix proposées ou ajouter l’identifiant d’une voix de votre compte.

### Première utilisation sans modèles

```bat
pipeline.cmd
```

La commande tente de télécharger MoSL v1 et DODa-10K et prépare les annotations dans `data\raw\live-sources`. Vérifier les licences, les signes, les références arabes et les traductions avant de confirmer. DODa-10K est réservé aux usages non commerciaux. Le format réel et l’accès aux deux sources restent à vérifier sur le portable. Le pipeline s’arrête en cas d’accès refusé ou de colonnes incompatibles.

Une archive locale `data\raw\live-sources\MSL-DataSet.zip` est aussi prise en charge. Son `metadata.csv` peut utiliser les colonnes `video_ID,video_path,annotation_path,keypoint_path,text`. Sans identités de signataires, les partitions sont faites par vidéo et cette limite figure dans les résultats. Après une erreur d’import, mettre à jour le code puis relancer `pipeline.cmd prepare` pour réutiliser les données déjà présentes. [Format MSL et reprise](docs/README.md#archive-msl-et-reprise-après-erreur-de-métadonnées)

Après confirmation, la commande vérifie le calcul sur la RTX 4060 du portable, prépare les partitions, entraîne quatre modèles et lance l’application. Les vidéos et textes d’entraînement restent hors de Git. [Détails, reprise et diagnostic](docs/README.md)

### Lancements suivants ou aperçu immédiat

```bat
DarijaSign.cmd
```

Le navigateur ouvre [la traduction en direct](http://127.0.0.1:3000). Avant la fin de l’entraînement, l’aperçu caméra et la lecture de texte saisi sont disponibles. Le statut **Traduction prête** réclame un modèle visuel et un traducteur pour la langue choisie. Aucun poids entraîné n’est fourni avec le code.

Pour arrêter le serveur sans effacer les modèles, exécuter `docker compose -f docker\compose.yaml --profile app down`.

### Démo KArSL expérimentale

La démo facultative utilise les vidéos de [KArSL-502](https://hamzah-luqman.github.io/KArSL/), une langue des signes arabe saoudienne, **pas la langue des signes marocaine**. Elle reconnaît uniquement cinq signes isolés : يبني، يكسر، يمشي، يحب، يكره. Le corpus précédent et ses modèles restent conservés. Les trois personnes du jeu sont séparées : une pour l’entraînement, une pour la validation et une pour le test. Ce petit nombre limite la généralisation.

Après `git pull --ff-only origin main`, et si la préparation DODa a déjà réussi :

```bat
pipeline.cmd prepare-karsl
pipeline.cmd weights
```

Le téléchargement KArSL représente environ 3,1 Go, sans compter les fichiers extraits et les images Docker. Prévoir environ 10 Go disponibles. Les fichiers se trouvent dans `data\raw\karsl-demo`. Contrôler les signes et les droits d’utilisation du jeu de données auprès de ses auteurs avant de confirmer. DODa est réservé aux usages non commerciaux. Après ces vérifications :

```bat
pipeline.cmd train-karsl --reviewed
pipeline.cmd evaluate-karsl
DarijaSign.cmd
```

Le nouveau modèle MobileNetV2–LSTM est entraîné localement sur la RTX 4060. La commande d’évaluation mesure les prédictions et refus sur le signataire de test ; elle ne garantit pas les performances sur d’autres personnes ou signes. Le seuil de confiance est choisi sur la validation lorsqu’il y a assez d’exemples corrects ; le jeu de validation ne permet pas de garantir le rejet des signes inconnus. Charger une **vidéo** de l’un des cinq signes : une image fixe ne permet pas de tester ce modèle temporel. L’interface indique quand le modèle KArSL est actif. La qualité des traductions produites par les modèles de texte doit aussi être vérifiée.

---

## Ancienne application Flask et expériences de recherche

Les sections suivantes décrivent les outils historiques et leurs environnements distincts. Pour la traduction en direct, utiliser les commandes Windows ci-dessus.

Application de vision par ordinateur pour étudier la reconnaissance de signes marocains, statiques et dynamiques, à partir d’une caméra ou d’une vidéo. Une glose est une étiquette de signe. Les sorties associent cette glose à une classe, à ses libellés documentés en arabe et en darija, à un intervalle vidéo et à un score de confiance.

Le laboratoire, la préparation des données, l’entraînement et l’interface sont disponibles. Le site indique **Aucun modèle entraîné** tant qu’aucun modèle réel n’a été produit. Les résultats techniques sur formes synthétiques sont exclus des pages de reconnaissance et d’évaluation.

## Installation sur CPU

Linux ou macOS, depuis la racine du dépôt avec Python 3.11.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m flask --app app run --port 3000
```

Windows 11, dans PowerShell avec Python 3.11 64 bits. L’appel direct évite de modifier la stratégie d’exécution de PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m flask --app app run --port 3000
```

Ouvrir `http://localhost:3000` depuis la machine qui lance Flask. Dans le cloud, utiliser une connexion autorisée au service si un port est configuré. La caméra du navigateur a besoin d’une connexion sécurisée ou de localhost et d’une permission du navigateur.

## GPU NVIDIA RTX 4060 sur Windows 11

1. Installer ou mettre à jour le pilote NVIDIA Windows compatible CUDA sous WSL. Dans PowerShell, activer WSL2 et installer Ubuntu avec `wsl --install -d Ubuntu`. Redémarrer si Windows le demande.
2. Dans Ubuntu, vérifier `nvidia-smi`. Installer Python 3.11 et créer le venv avec les commandes Linux ci-dessus. Garder le dépôt et le corpus sur le système de fichiers Linux de WSL.
3. Dans ce venv, installer les bibliothèques GPU et vérifier le périphérique visible par TensorFlow.

```sh
python -m pip install 'tensorflow[and-cuda]==2.18.1'
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

Commencer avec un lot de 8. Si la mémoire est insuffisante, réduire à 4 ou 2 avec `--batch-size`. Le projet active l’allocation progressive de mémoire lorsque le GPU est accessible. La 4060 et WSL2 n’ont pas été testés dans ce cloud. [Guide TensorFlow](https://www.tensorflow.org/install/pip) · [Guide NVIDIA pour WSL](https://docs.nvidia.com/cuda/wsl-user-guide/)

## Google Colab

Importer le dépôt dans `/content/DarijaSign-` et ouvrir [05_model_training.ipynb](notebooks/05_model_training.ipynb). Le notebook installe un interpréteur Python 3.11 séparé, affiche le périphérique TensorFlow et lance les commandes du projet sur un corpus et un manifeste fournis. Pour le GPU, sélectionner **Modifier le type d’exécution → GPU**. Sauvegarder les répertoires de résultats vers un stockage autorisé avant la fin de la session. [06_evaluation.ipynb](notebooks/06_evaluation.ipynb) lit les rapports. Les six notebooks peuvent également être utilisés depuis un noyau Jupyter local Python 3.11, installé séparément.

## Données et entraînement

Consulter la [fiche des jeux de données](DATASET_CARD.md) pour vérifier la licence et normaliser les annotations avant import. Le pipeline valide les vidéos et conserve les libellés présents dans les sources. Il exclut les copies exactes et tente un partage par personne. Les répartitions restent approximatives lorsqu’il y a peu de signataires.

```sh
python -m scripts.prepare_dataset data/raw/annotations.csv --max-classes 50
python -m scripts.analyze_dataset data/manifests/signs.csv

python -m scripts.train data/manifests/signs.csv cnn_bilstm rgb-v1
python -m scripts.train data/manifests/signs.csv motion_gru mouvement-v1
python -m scripts.train data/manifests/signs.csv svm svm-v1

python -m scripts.evaluate data/manifests/signs.csv artifacts/models/rgb-v1
python -m scripts.evaluate data/manifests/signs.csv artifacts/models/mouvement-v1
python -m scripts.evaluate data/manifests/signs.csv artifacts/models/svm-v1
```

Les paramètres sont dans `config.yaml`. Le défaut utilise 32 images de 112 × 112, un lot de 8, un taux de 0,001, 100 époques au maximum et une patience de 10. Les augmentations géométriques et photométriques sont cohérentes dans un clip. Aucun retournement horizontal par défaut. La validation et le test restent intacts. Le CLI accepte `--config`, `--epochs` et `--batch-size`.

Exécuter les trois modèles classiques, les deux modèles neuronaux principaux et les ablations sur un manifeste fixe.

```sh
python -m scripts.benchmark data/manifests/signs.csv etude01
```

| Comparaison | Variantes exécutées |
| --- | --- |
| Image brute ou filtrée | RGB brut + BiLSTM contre gris filtré + BiLSTM |
| Apport de la segmentation | RGB segmenté + BiLSTM contre RGB brut + BiLSTM |
| Apport du flux | GRU avec Lucas–Kanade et Farnebäck contre GRU avec mouvement et trajectoires sans flux |
| Apport de la récurrence | CNN–BiLSTM contre le même CNN, avec une moyenne des images à la place des LSTM |

Les courbes, matrices et tableaux par modèle sont dans `artifacts/metrics/`. La comparaison globale est dans `artifacts/plots/`. Utiliser un préfixe inédit pour une nouvelle expérience. Le volet par condition s’appuie sur les conditions documentées dans le manifeste. Un écart entre variantes a besoin d’un jeu de test représentatif pour être interprété.

## Chaîne de traitement

```mermaid
flowchart LR
  A[Caméra ou vidéo] --> B[Décodage et horodatage]
  B --> C[Prétraitement]
  C --> D[Segmentation et contours]
  D --> E[Caractéristiques spatiales et suivi]
  C --> F[Séquence RGB]
  E --> G[Modèle classique ou GRU]
  F --> H[CNN et BiLSTM]
  G --> I[Confiance, rejet, gloses]
  H --> I
  I --> J[Évaluation ou interface]
```

```mermaid
flowchart TD
  A[32 images RGB] --> B[3 blocs Conv2D, BatchNorm, ReLU et pooling]
  B --> C[Moyenne spatiale par image]
  C --> D[BiLSTM 128]
  D --> E[LSTM 64]
  E --> F[Dense 128, dropout, softmax]
  G[32 vecteurs de mouvement] --> H[Masquage et BiGRU 64]
  H --> I[GRU 32]
  I --> J[Dense 64, dropout, softmax]
```

La [correspondance académique](COURSE_MAPPING.md) explique convolution, histogramme, gaussien, Otsu, gradients, flux, CNN et mémoire LSTM. La [fiche des modèles](MODEL_CARD.md) décrit les entrées et les limites. Pour l’extension MediaPipe, créer un environnement séparé avec `mediapipe==0.10.21` et utiliser `vision.landmarks.LandmarkComparison` comme gestionnaire de contexte. Cette comparaison utilise le schéma de points de repère de MediaPipe.

## Interface et acquisition

- **Tableau de bord** · Modèle actif, corpus indexé, signes et scores réellement présents.
- **Reconnaissance** · Sélection de caméra, résolution et cadence, aperçu, pause, arrêt, capture manuelle et mode automatique. Le mode vidéo accepte un signe isolé ou une suite expérimentale. Le flux est activable. L’historique conserve les gloses acceptées durant la session.
- **Laboratoire CV** · Original, gris, histogramme, image filtrée, masque, bords, contours, flux et trajectoires synchronisés. Sélectionner une méthode ou changer les paramètres géométriques. Une vidéo de laboratoire doit être décodable par le navigateur.
- **Jeux de données** · Distribution, aperçu des premières vidéos du manifeste et conservation explicite de nouveaux échantillons après consentement.
- **Évaluation** · Courbes, matrices de confusion et rapports par modèle lorsqu’ils ont été produits.

Une vidéo en direct reste en mémoire durant la session de traitement. Utiliser le formulaire de consentement du gestionnaire pour conserver l’original. En CLI, l’acquisition locale OpenCV permet de choisir le numéro de caméra et la durée.

```sh
python -m scripts.record_samples data/raw/recordings/exemple.mp4 --camera 0 --seconds 4 --consent
```

La détection automatique suit les phases `IDLE → DETECTING → RECORDING → CLASSIFYING → RESULT → IDLE`. Le mouvement et la stabilité guident la capture. Le mode manuel donne un intervalle plus précis. À la fin d’un geste, les clips sont rééchantillonnés en ordre chronologique, puis les scores de fenêtres voisines sont combinés. Le seuil, la temporisation et la suppression de répétition réduisent les sorties incertaines. Pour les démonstrations, garder la caméra stable et le haut du corps dans le cadre.

## API HTTP

Le navigateur envoie un JPEG à la fois et attend son résultat avant d’envoyer l’image suivante. Les actions de streaming sont associées au cookie de session. Les téléversements vidéo sont temporaires, sauf si la conservation est explicitement demandée. Les erreurs de validation d’API renvoient `error` et `code` en JSON.

| Route | Requête ou sortie |
| --- | --- |
| GET `/api/health` | Disponibilité et état du modèle |
| GET `/api/models` | Modèles locaux, version active et scores de validation |
| GET `/api/classes` | Catalogue des signes et libellés |
| GET `/api/metrics` | Mesures de test produites par l’évaluation |
| POST `/api/predict` | Multipart `frame` JPEG/PNG. Actions `reset`, `manual`, `finish`, `auto`. Renvoie phase, FPS, image et résultat éventuel. |
| POST `/api/predict-video` | Multipart `video` et `mode` optionnel, `isolated` ou `continuous`. |
| POST `/api/preprocess` | Multipart `frame`, ainsi que `filter`, `kernel`, `segmentation`, `threshold`, `morphology`, `edges`, `angle`, `dx`, `dy`, `interpolation` ou `timestamp`. |
| POST `/api/record-sample` | Multipart `video`, `sign_id`, `gloss`, `consent=true` et champs de contexte facultatifs. |
| GET/DELETE `/api/history` | Lire ou vider l’historique reconnu de la session. |
| GET `/api/dataset` | Classes, effectifs et échantillons. |
| GET `/api/dataset/<video_id>` | Vidéo indexée. Ajouter `/preview` pour un aperçu JPEG en flux si le navigateur ne décode pas le conteneur. |

Limites par défaut de 64 Mio et 120 secondes pour les vidéos, 1 Mo et 4 mégapixels pour les images. Les images du flux sont envoyées en JPEG par requête multipart. Ce serveur de développement est prévu pour une session locale ou une instance de travail privée. Les sessions de reconnaissance sont en mémoire par processus. Pour une application multi-utilisateurs, ajouter authentification et stockage/session partagés avant exposition.

## Phase 2 et dépannage

L’interface prévue pour une future phase est `sequence` ou l’historique de session, dans l’ordre de capture. Chaque élément reconnu contient `sign_id`, `gloss`, `arabic_label`, `darija_label`, `confidence`, `start_timestamp`, `end_timestamp`, `model_version` et `top_predictions`. Un module distinct pourra consommer cette liste. La Phase 1 préserve les gloses, leur ordre et les limites des gestes.

- **Aucun modèle entraîné.** Préparer les données vérifiées, terminer l’entraînement, puis vérifier la présence d’un dossier avec `metadata.json` et le modèle sous `artifacts/models`.
- **Pas de caméra.** Vérifier les permissions et l’accès à la caméra en HTTPS ou sur localhost. En WSL, privilégier le navigateur Windows pour la caméra. Dans le cloud, essayer une vidéo locale si aucun périphérique vidéo n’est disponible.
- **Vidéo illisible.** Conserver l’original et essayer une copie MP4 H.264 ou WebM VP8. La prise en charge des conteneurs dépend du codec.
- **Partition impossible.** Examiner le CSV de rejets, réduire le nombre de classes ou réunir davantage d’exemples et de signataires.
- **Mendeley bloqué.** Vérifier l’autorisation réseau de `data.mendeley.com` ou importer les fichiers obtenus via la page officielle. Vérifier séparément le domaine de téléchargement annoncé par le dépôt.
- **GPU absent.** Afficher les périphériques TensorFlow. CPU, WSL2 et Colab suivent les instructions précédentes. En cas de manque de mémoire, réduire le lot.
- **Laboratoire ambigu.** Changer de filtre ou de segmentation, améliorer le contraste et comparer l’original aux contours. La couleur, les ombres et la scène peuvent générer de faux candidats.

Le dépôt contient les modules `vision/` et `models/`, les commandes `scripts/`, les notebooks, les tests et les répertoires `data/` et `artifacts/`. Les points d’entrée principaux restent `app.py` et `python -m scripts.…`.
