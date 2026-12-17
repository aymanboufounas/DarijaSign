# DarijaSign AI · Studio local

[Rapport technique et état des expérimentations](rapport.md) · [Données](../datasets/README.md) · [Schéma SQL](schema.sql) · [Contrat REST](openapi.json)

Studio est la nouvelle application React et FastAPI. Le README à la racine décrit la première application Flask. Les deux versions utilisent des environnements Python distincts. Le compte NVIDIA et les GPU distants sont exclus du parcours Studio.

**État initial** — L’interface, la caméra, les repères MediaPipe, l’enregistrement autorisé et les imports peuvent être utilisés sans entraînement. Pour obtenir une traduction, il faut un modèle de reconnaissance, une référence arabe vérifiée pour la classe et un modèle de texte dans la langue choisie. Aucun poids entraîné ni corpus privé n’est distribué.

## Installation sur le portable

Utiliser Linux x86-64 ou WSL2 Ubuntu avec le dépôt sur le système de fichiers Linux, par exemple dans le dossier personnel. Sous Windows, installer le pilote NVIDIA Windows compatible WSL et activer l’intégration Docker de la distribution. Utiliser le navigateur Windows pour la caméra. Ne pas installer de pilote noyau NVIDIA Linux dans WSL.

Prérequis à la racine du projet dans une extraction neuve de l’archive : Python 3.11 avec venv, Node.js 22.12+ et npm, Git, Docker avec Compose v2, bibliothèques système OpenGL et GLib. Vérifier que Docker sait monter les sockets Unix du système Linux. Le chemin de la racine doit être court pour respecter la limite des sockets Unix.

```bash
nvidia-smi
docker compose version
bash scripts/rtx4060.sh
source .venv/bin/activate
(cd frontend && npm ci && npm run build)
sh scripts/database.sh
python -m pytest -q
python -m uvicorn backend.app:app --host 127.0.0.1 --port 3000 --ws-max-size 4000000
```

Dans un second terminal à la racine, lancer `.venv/bin/python -m scripts.verify_studio`. Ouvrir le port local 3000 dans le navigateur. Le test utilise une image vide et vérifie que la requête sans modèle ne produit aucun signe. En développement, lancer Uvicorn sur 9000 et `npm run dev` depuis frontend pour utiliser le proxy Vite. Utiliser un seul processus API et éviter le rechargement automatique lors de l’entraînement.

Le script RTX vérifie le nom de la carte, installe TensorFlow avec ses dépendances CUDA et cuDNN, active la croissance mémoire et la précision mixte, puis exige une véritable multiplication matricielle sur la carte. En cas d’échec, contrôler le pilote, WSL2 et le Python activé. Ne pas lancer de tâche payante. Pour utiliser seulement les fonctions sans GPU, créer un venv 3.11 et installer `python -m pip install -r backend/requirements.txt` à la place du script RTX. L’entraînement Studio reste verrouillé.

### Docker et confidentialité

`docker compose -f docker/compose.yaml --profile app up --build -d` démarre la base et l’application sans GPU. Arrêter auparavant tout serveur local sur le même port. La commande `docker compose -f docker/compose.yaml --profile app down` conserve le volume de données. Pour l’entraînement local, lancer seulement la base avec `sh scripts/database.sh` et utiliser le Python de la RTX. Si Docker Desktop ne partage pas le socket, utiliser Docker Engine dans Linux ou fournir au backend une URL SQLAlchemy `DATABASE_URL` vers une base PostgreSQL privée déjà sécurisée, avec le dialecte postgresql+psycopg.

La base par défaut ne possède aucune interface TCP. Elle accepte les processus ayant accès au socket privé dans data/processed/pgsocket. Garder le répertoire privé. Ne pas servir cette version monoposte sur Internet ou à plusieurs utilisateurs. Les vidéos restent dans data/raw/studio après consentement. L’historique est enregistré à la demande. Supprimer aussi les copies exportées, manifestes et artefacts dérivés concernés lors d’un retrait.

Gemini TTS est facultatif. Configurer `GEMINI_API_KEY` uniquement dans l’environnement du serveur avant le démarrage. Ne jamais créer de variable VITE pour cette clé. Cliquer sur Écouter transmet le texte à Google et peut relever de sa tarification. Les fichiers audio sont limités à un cache mémoire de 16 entrées. Les textes restent accessibles en cas de panne. Vérifier la disponibilité du modèle de synthèse et les tarifs sur le compte avant tout essai réel.

## Expérimentations sur la RTX 4060 du portable

Après [préparation des données](../datasets/README.md), choisir des noms de versions uniques. Les données vidéo se nomment ici mosl, les textes parallel. Commencer par un lot de quatre et descendre à deux puis un si nécessaire. Lancer une seule expérience à la fois, via le tableau de bord ou la ligne de commande. Les commandes suivantes sont des exemples pour des données réelles déjà contrôlées.

```bash
python -m ai.training.device
python -m scripts.train data/manifests/mosl.csv svm svm01
python -m scripts.train data/manifests/mosl.csv forest forest01
python -m ai.training.run cnn_v1 mosl cnn --batch 4
python -m ai.training.run lstm_v1 mosl lstm --batch 4
python -m ai.training.run bilstm_v1 mosl bilstm --batch 4
python -m ai.training.run cnn_lstm_v1 mosl cnn_lstm --batch 4
python -m ai.training.run hybrid_v1 mosl hybrid --batch 4
python -m ai.training.run darija_v1 parallel darija --encoder bi
python -m ai.training.run french_v1 parallel french --encoder bi
python -m ai.training.run english_v1 parallel english --encoder bi
```

Les deux références scikit-learn tournent sur le CPU du portable et sont réservées à l’étude hors ligne. Leurs artefacts ne sont jamais chargés dans Studio. Les notebooks 07 à 14 utilisent les mêmes commandes TensorFlow et leurs commutateurs de calcul sont désactivés à l’ouverture. Installer Jupyter dans le venv si souhaité. Pour comparer les encodeurs linguistiques, utiliser `--encoder uni` avec une autre version. Les options incluent `--rate`, `--batch`, `--epochs` et `--optimizer adamw`.

La page Entraînement pilote les sous-processus lancés par l’API. Les courbes sont mises à jour à la fin de chaque époque. Après interruption, reprendre avec les mêmes paramètres et le même manifeste. Keras recharge la dernière sauvegarde d’époque disponible. Les compteurs de patience et l’ordre des augmentations peuvent différer après reprise. Consulter training.log pour les échecs du tableau de bord. TensorBoard peut être lancé avec `tensorboard --logdir artifacts/models/studio`.

Comparer d’abord les validations, puis figer les modèles avant le test. Exemples d’évaluation pour des versions terminées :

```bash
python -m scripts.evaluate data/manifests/mosl.csv artifacts/models/svm01
python -m ai.evaluation.report hybrid_v1
python -m ai.evaluation.report darija_v1
python -m scripts.latency data/raw/clip.mp4 --run hybrid_v1
```

Le dossier artifacts/models/studio de chaque expérience reçoit le fichier .keras, les métadonnées, les vocabulaires éventuels et les rapports produits. Choisir un modèle visuel dans Paramètres. Seul un traducteur unique est choisi automatiquement, sinon sélectionner sa version. Un export ZIP complet doit être décompressé dans le dossier portant le nom de l’expérience. Charger uniquement ses propres modèles de confiance.

## API

Le contrat REST est disponible dans [openapi.json](openapi.json) et sur la route /docs du serveur.

| Route | Usage |
|---|---|
| GET /api/health | État SQL, inventaire des modèles, présence de la configuration audio et télémétrie locale |
| POST /api/recognize | Multipart file, language, run, translator. JPEG, PNG, WebP ou clip de 12 s maximum |
| WS /ws/live | Paramètres run, translator, language et overlay. Envoyer un JPEG binaire puis attendre la réponse JSON avant la trame suivante. Le cadrage carré correspond aux coordonnées normalisées des points. |
| POST /api/translate | JSON text en arabe, language parmi darija, french et english, translator facultatif |
| POST /api/speech | Même structure, avec voice. Réponse WAV mono 24 kHz, indisponibilité 503 ou 502, quota 429 |
| GET et POST /api/datasets | Statistiques et import multipart file, name et category parmi visual et text |
| POST /api/samples | Multipart file et annotation JSON avec consent explicite |
| GET, PUT et DELETE /api/samples/{id} | Prévisualisation, modification et retrait |
| GET et POST /api/jobs, DELETE /api/jobs/{run} | État, création, reprise et annulation |
| GET /api/metrics et /api/models/{run} | Mesures de test et archive du modèle terminé |
| GET et POST /api/history, DELETE /api/history/{id} | Historique local volontaire |

Le serveur conserve au plus 24 images compactes par connexion. Un signe isolé accepté est accompagné de la confiance et de la durée de fenêtre. Les sorties de plusieurs signes sont juxtaposées. Une séquence de gloses ne constitue pas une phrase arabe.
