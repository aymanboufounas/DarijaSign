# DarijaSign AI · Traduction en direct

[Rapport technique et état des expérimentations](rapport.md) · [Données](../datasets/README.md) · [Schéma SQL](schema.sql) · [Contrat REST](openapi.json)

La version Docker destinée au portable ouvre une seule page. L’image de production utilise `backend.app:live_app`, sans base de données, sans accès au corpus et avec un montage en lecture seule des modèles. Le serveur de recherche `backend.app:app` conserve les outils d’import, de collecte et d’évaluation pour les développeurs.

## Windows 11 et RTX 4060

Activer WSL 2 dans Docker Desktop, démarrer Docker et installer le pilote NVIDIA Windows compatible WSL. Dans CMD, ouvrir le dossier du dépôt. Lancer `pipeline.cmd` pour le parcours complet. Pour séparer les étapes, utiliser les commandes suivantes.

1. `pipeline.cmd prepare` télécharge les sources, conserve les fiches de licence et crée les tables de travail dans `data\raw\live-sources`. Consulter les fichiers et contrôler l’usage autorisé, la correspondance vidéo–mot, les identités disponibles et les références multilingues avec des personnes qualifiées. Les téléchargements peuvent être volumineux. Le format MSL décrit ci-dessous a été reproduit dans les tests locaux. L’acquisition complète et le GPU restent à vérifier sur le portable.
2. Une fois les droits et annotations vérifiés, `pipeline.cmd train --reviewed` confirme la revue et lance hors ligne les calculs avec la RTX 4060. Cette option ne remplace aucune valeur explicite à faux. Si les sources sont incompatibles, le pipeline accepte aussi les deux [tables locales documentées](../datasets/README.md) dans `data\raw` avec leurs propres colonnes de revue. Utiliser alors `pipeline.cmd train`.
3. `DarijaSign.cmd` ouvre le service sur [localhost](http://127.0.0.1:3000). Il peut aussi fonctionner en parallèle de l’entraînement. La page vérifie les modèles toutes les huit secondes. Sélectionner une langue, autoriser la caméra et cadrer les mains et le haut du corps. Le CNN–LSTM attend une vidéo ou plusieurs images de la caméra. Le mode Image demande un modèle CNN statique distinct.
4. Pour arrêter l’application, utiliser `docker compose -f docker\compose.yaml --profile app down`. Pour reprendre un entraînement interrompu, relancer la commande de l’étape 2 sur les mêmes sources.

La préparation sépare les signataires lorsqu’ils sont tous documentés et les groupes de textes. Si toutes les identités sont absentes, elle répartit les vidéos par classe et signale que des personnes peuvent être communes aux partitions. Le premier entraînement utilise jusqu’à 50 classes de signes isolés. Les trois suivants apprennent à traduire depuis les références arabes. Les paires qui dépassent la longueur du modèle sont écartées de l’apprentissage et de la validation, avec un décompte dans les journaux. La qualité des traductions de mots isolés issus de ces corpus doit être évaluée. Les sorties sont juxtaposées et la grammaire de phrases signées continues reste hors périmètre.

### Archive MSL et reprise après erreur de métadonnées

Placer `MSL-DataSet.zip` dans `data/raw/live-sources`. Le lecteur accepte le `metadata.csv` contenant `video_ID,video_path,annotation_path,keypoint_path,text`, y compris les chemins Windows comme `MSL-DataSet\videos\v1.mp4`. Le champ `text` fournit la référence arabe et l’étiquette de classe. Des vidéos portant le même texte partagent la même classe. `video_ID` identifie uniquement le clip.

Ce format ne fournit aucune identité de signataire ni traduction anglaise. Les identités et la traduction darija absentes restent vides. Les modèles de traduction apprennent séparément sur `aligned.csv`. Les fichiers NPY externes restent conservés dans l’archive extraite, et le modèle recalcule ses propres points anatomiques.

Après mise à jour avec `git pull --ff-only origin main`, relancer `pipeline.cmd prepare`. Cette commande reconstruit l’image et réutilise l’extraction ainsi que le fichier DODa déjà préparé. Il est inutile de supprimer les données ou les volumes Docker.

Pour ce corpus sans identités, l’entraînement utilise une partition par vidéo stratifiée par classe. Les métadonnées du modèle et le rapport d’évaluation portent `split_protocol=video_stratified`. Les résultats ne permettent pas de mesurer la généralisation à de nouvelles personnes. Quand les identités sont complètes, le protocole reste `signer_independent`. Les identités partiellement renseignées déclenchent une erreur afin de clarifier le protocole.

L’entraînement exige toujours au moins deux classes distinctes et décodables. Avec des identités de signataires, chaque classe doit contenir cinq vidéos et trois personnes. Si aucune identité n’est fournie, trois vidéos par classe sont acceptées afin d’alimenter train, validation et test. Ce dernier cas produit seulement une démonstration technique, car chaque partition ne contient qu’un exemple par classe et des personnes peuvent être partagées. L’import réussi ne garantit pas cette couverture. Aucune vidéo n’est dupliquée pour atteindre un seuil.

Les modèles terminés sont identifiés par le manifeste et ses empreintes. Dans `artifacts/models/studio`, les fichiers `progress.json` donnent les mesures par époque. Un fichier `complete.json` apparaît après rechargement du modèle et calcul des empreintes. Une nouvelle exécution vérifie les sorties existantes avant de les réutiliser.

En cas d’erreur Docker de type GPU, vérifier le moteur WSL 2, le pilote et `nvidia-smi`. Le pipeline exige un calcul TensorFlow sur la carte avant tout entraînement. Les crédits de calcul distants sont inutilisés.

### Démo expérimentale KArSL

Le parcours `pipeline.cmd prepare-karsl`, `pipeline.cmd weights`, puis, après revue des droits et annotations, `pipeline.cmd train-karsl --reviewed` est détaillé dans le [guide Windows](../README.md#démo-karsl-expérimentale). Il prépare séparément cinq classes des vidéos [KArSL-502 des auteurs](https://hamzah-luqman.github.io/KArSL/) et réutilise les textes DODa déjà présents. Il ne remplace pas le corpus MSL. Le jeu KArSL décrit une langue des signes saoudienne et ne constitue pas une évaluation de la langue des signes marocaine.

Le backbone MobileNetV2 est gelé et ses poids ImageNet téléchargés séparément sont vérifiés avant l’entraînement. Chaque classe comporte plusieurs enregistrements, mais seuls trois signataires sont disponibles : chaque partition en contient un seul. Le seuil du modèle est estimé avec la validation si les critères de précision et d’effectif sont satisfaits ; sinon il reste à 0,8. Cette calibration ne mesure pas le rejet de signes extérieurs aux cinq classes. `pipeline.cmd evaluate-karsl` teste le modèle terminé le plus récent sur son signataire réservé et écrit son rapport dans `artifacts/models/studio/<run>/metrics.json`. Une bonne mesure sur cette seule personne ne suffit pas à établir une performance générale.

## ElevenLabs

Si Mendeley renvoie HTTP 403, ouvrir [la page officielle MoSL v1](https://data.mendeley.com/datasets/23phgyt3mt/1) dans le navigateur Windows. Télécharger l’archive complète et l’enregistrer sous `data/raw/live-sources/mosl-v1.zip`. Relancer `pipeline.cmd`. L’archive locale permet de continuer sans appeler les métadonnées Mendeley. La licence reste à vérifier sur la page officielle avant de confirmer l’entraînement. Le fichier DODa déjà préparé est conservé. Si la page officielle refuse aussi l’accès, l’acquisition MoSL reste bloquée et il faut obtenir les fichiers auprès des auteurs.

Créer le fichier local `.env` selon [les commandes Windows](../README.md). Utiliser une clé avec le seul droit de synthèse vocale. Après modification du fichier, relancer `DarijaSign.cmd`. La clé est transmise au conteneur de traduction uniquement. Garder le fichier privé. Toute facturation de la voix dépend du compte ElevenLabs.

Cliquer sur **Écouter** envoie le texte affiché, la langue et la voix au service ElevenLabs. Le serveur utilise `eleven_flash_v2_5` et renvoie du MP3. Pour la darija, il demande la langue arabe. Vérifier la prononciation marocaine de la voix retenue. Les 16 derniers résultats audio peuvent rester en mémoire jusqu’à l’arrêt du service. La traduction reste utilisable en cas d’indisponibilité audio.

## Installation de recherche sur Linux ou WSL 2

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

### Base locale de recherche

La base ne possède aucune interface TCP. Elle accepte les processus ayant accès au socket dans data/processed/pgsocket. Garder le répertoire privé et réserver le serveur à un seul utilisateur local. L’API de collecte enregistre les vidéos dans data/raw/studio après consentement. Lors d’un retrait, supprimer aussi les copies exportées, les manifestes et les artefacts dérivés concernés.

## Expérimentations sur la RTX 4060 du portable

Après [préparation des données](../datasets/README.md), choisir des noms de versions uniques. Les données vidéo se nomment ici mosl, les textes parallel. Commencer par un lot de quatre et descendre à deux puis un si nécessaire. Lancer une seule expérience à la fois, en ligne de commande. Les commandes suivantes sont des exemples pour des données réelles déjà contrôlées.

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

Keras recharge la dernière sauvegarde d’époque disponible après interruption. Les compteurs de patience et l’ordre des augmentations peuvent différer après reprise. TensorBoard peut être lancé avec `tensorboard --logdir artifacts/models/studio`.

Comparer d’abord les validations, puis figer les modèles avant le test. Exemples d’évaluation pour des versions terminées :

```bash
python -m scripts.evaluate data/manifests/mosl.csv artifacts/models/svm01
python -m ai.evaluation.report hybrid_v1
python -m ai.evaluation.report darija_v1
python -m scripts.latency data/raw/clip.mp4 --run hybrid_v1
```

Le dossier artifacts/models/studio de chaque expérience reçoit le fichier .keras, les métadonnées, les vocabulaires éventuels et les rapports produits. La page choisit automatiquement le modèle compatible terminé le plus récemment pour chaque rôle. Un export ZIP complet doit être décompressé dans le dossier portant le nom de l’expérience. Charger uniquement ses propres modèles de confiance.

## API

Les cinq premières routes du tableau sont actives sur la version Docker. Le contrat REST complet du serveur de recherche est disponible dans [openapi.json](openapi.json) et sur la route /docs du serveur.

| Route | Usage |
|---|---|
| GET /api/health | Langues disponibles, reconnaissance et configuration audio. État SQL et inventaire détaillé sur le serveur de recherche |
| POST /api/recognize | Multipart file, language, run, translator. JPEG, PNG, WebP ou clip de 12 s maximum |
| WS /ws/live | Paramètres run, translator, language et overlay. Envoyer un JPEG binaire puis attendre la réponse JSON avant la trame suivante. Le cadrage carré correspond aux coordonnées normalisées des points. |
| POST /api/translate | JSON text en arabe, language parmi darija, french et english, translator facultatif |
| POST /api/speech | Même structure, avec voice. Réponse MP3 44,1 kHz, indisponibilité 503 ou 502, quota 429 |
| GET et POST /api/datasets | Statistiques et import multipart file, name et category parmi visual et text |
| POST /api/samples | Multipart file et annotation JSON avec consent explicite |
| GET, PUT et DELETE /api/samples/{id} | Prévisualisation, modification et retrait |
| GET et POST /api/jobs, DELETE /api/jobs/{run} | État, création, reprise et annulation |
| GET /api/metrics et /api/models/{run} | Mesures de test et archive du modèle terminé |
| GET et POST /api/history, DELETE /api/history/{id} | Historique local volontaire |

Le serveur conserve au plus 48 images compactes par connexion pour le modèle ASL et 24 pour les anciens modèles. Un signe isolé accepté est accompagné de la confiance et de la durée de fenêtre. Les sorties de plusieurs signes sont juxtaposées. Une séquence de gloses ne constitue pas une phrase arabe.
