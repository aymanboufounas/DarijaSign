# DarijaSign AI · Rapport technique et expérimental

## Question et périmètre

Peut-on reconnaître 50 à 100 signes marocains isolés chez des personnes absentes de l’entraînement, puis traduire leur texte arabe de référence dans trois langues avec une latence exploitable sur ordinateur portable ? Les validations actuelles portent sur le logiciel et ses interfaces. La question linguistique et la performance des modèles restent ouvertes. Aucune classe ne dispose encore d’une évaluation réelle dans ce livrable.

## Architecture

```mermaid
flowchart LR
    U[React et TypeScript] -->|JPEG WebSocket ou fichier REST| A[FastAPI]
    A --> V[OpenCV]
    V --> R[Images RGB]
    V --> H[MediaPipe local]
    R --> C[CNN]
    H --> F[Points, angles et vitesses]
    C --> K[Classifieur Keras local]
    F --> K
    K --> Q{Seuil et classe}
    Q -->|Rejet| U
    Q -->|Signe accepté| T[Référence arabe vérifiée]
    T --> N[SentencePiece et Seq2Seq local]
    N --> U
    U -->|Lecture à la demande| S[Backend ElevenLabs]
    S -->|MP3| U
    B2[API de recherche séparée] -->|Collecte consentie et historique volontaire| P[(PostgreSQL)]
```

```mermaid
flowchart TD
    D[Sources et autorisations] --> B[Audit, dédoublonnage et révision]
    B --> G[Groupes par personne ou famille de textes]
    G --> L[Entraînement]
    G --> W[Validation]
    G --> T[Test réservé]
    L --> X[Processus local sur RTX 4060]
    W --> X
    X --> M[Meilleur modèle Keras et empreinte]
    M --> E[Évaluation finale]
    T --> E
    E --> A[Rapports et graphiques]
```

Les 12 tables PostgreSQL sont décrites dans [schema.sql](schema.sql). Les annotations relient échantillons et classes. Les échantillons pointent vers une personne pseudonymisée et un jeu. Les tâches et l’historique sont persistants. Dans ce prototype les modèles et mesures restent sur disque, les préférences dans le navigateur et l’audio en mémoire. Les tables réservées à leurs futures métadonnées ne constituent pas une gestion multi-utilisateurs.

## Méthode

- **Données** — Consulter le [registre](../datasets/README.md). Empreintes SHA-256 des vidéos et contrôle de couverture par classe. Le partage initial vise 70/15/15. La séparation des personnes est prioritaire. Les copies réencodées et les identités communes entre corpus exigent une vérification indépendante.
- **Vision** — Le CNN statique reçoit une image centrale de 96 × 96. Les architectures temporelles rééchantillonnent 16 images. L’extracteur local MediaPipe Holistic fournit 33 points de pose, 42 des mains et 12 du visage. Les coordonnées sont centrées et mises à l’échelle par les épaules, la profondeur est relative par sous-ensemble. Les lacunes brèves sont interpolées, la visibilité observée reste distincte. Pour chaque instant, 87 points × 8 attributs et 12 angles donnent 708 variables. Les vitesses sont des différences divisées par le temps écoulé. Une occultation prolongée peut entraîner un rejet.
- **Comparaisons** — Références SVM et forêt aléatoire hors ligne. Cinq architectures visuelles locales disponibles dans Studio : CNN, LSTM, Bi-LSTM, CNN–LSTM et fusion CNN–Bi-LSTM. L’augmentation est limitée à l’apprentissage. La segmentation classique et les architectures expérimentales U-Net et DeepLabv3+ léger sont séparées du chemin en direct. Aucun masque de vérité terrain n’est fourni. Mask R-CNN est reporté.
- **Décision** — Les scores de plusieurs fenêtres de clips longs sont moyennés. Seuil initial de 0,80 à calibrer sur la validation. Un réseau peut être excessivement confiant sur des entrées inconnues. Prévoir de vrais négatifs, des séquences sans signe et des classes inédites. Le score softmax ne garantit pas la fiabilité. La capture en direct attend 16 images, soit environ une seconde à 15 images par seconde avant même le calcul. Les images futures d’un Bi-LSTM restent bornées par cette fenêtre.
- **Traduction** — Le texte arabe associé à une classe alimente un modèle par cible. Normalisation Unicode, sous-mots BPE ajustés uniquement sur train, masquage du remplissage, encodeur LSTM ou bidirectionnel et décodeur LSTM à attention croisée. La longueur maximale est bornée. Une sortie invalide est rejetée. La concaténation de sorties isolées ne traduit pas la syntaxe d’une phrase signée. Aucun service de traduction externe. Le Transformer multilingue et la traduction continue alignée sont reportés.
- **Optimisation** — Graine 42, Adam ou AdamW, pondération des classes visuelles, dropout, réduction du taux, arrêt anticipé, journal TensorBoard, sauvegarde du meilleur modèle et reprise par époque. Vérifier le chargement et la précision numérique sur la carte cible avant de déployer.

## Éléments mesurés

| Contrôle | Résultat de l’instance cloud |
|---|---|
| Python 3.11.18 et TensorFlow 2.18.1 | Produit matriciel CPU vérifié, aucun GPU exposé |
| Tests Python | 36 réussis, 17 avertissements, aucun échec |
| Keras | Passages avant de dimensionnement, masquage et structures sérialisables. Aucun poids expérimental publié |
| PostgreSQL 16, FastAPI et Docker | SQL, page HTML, API, JPEG et WebSocket validés sur hôte et dans le conteneur |
| Navigateur Chromium | 360, 390, 1 024 et 1 440 px, caméra simulée, import d’image, page unique, aucun débordement horizontal détecté |
| Aller-retour local JPEG/PNG sans modèle | Une image PNG de contrôle, un échauffement puis 10 requêtes. Moyenne 14,23 ms, P95 14,99 ms sur cette instance. Mesure du transport et du décodage uniquement |
| Synthèse vocale | Tests simulés du protocole ElevenLabs MP3, cache, quota 429 et absence de clé. Aucun essai vocal réel |
| Budget GPU | Aucune allocation, aucune utilisation des crédits, dépense cloud de 0 USD. Coût électrique du portable non mesuré |

Les données de formes synthétiques de Pytest restent temporaires. Les taux de reconnaissance, BLEU, chrF, performances sur la RTX et qualité de la voix ne sont pas mesurés. Les fichiers metrics.json sont générés uniquement à partir d’expériences réalisées. Les étapes CUDA, entraînement prolongé, annulation et restauration sur GPU restent à valider sur le portable.

## Évaluation à réaliser

1. Auditer les droits et les étiquettes avec des personnes maîtrisant la langue des signes marocaine. Établir une procédure de retrait. Définir les signes statiques et dynamiques et sélectionner les classes disposant de répétitions et de personnes suffisantes.
2. Geler les partitions et les empreintes. Comparer les modèles sur le même corpus. Mesurer précision, rappel, exactitude, F1 macro et pondéré, rejets et confusion par classe. Rapporter la dispersion entre personnes, les gestes rapides, les fonds, les distances, l’éclairage et les occultations. Les contrôles synthétiques ne remplacent pas ces essais.
3. Sur les textes alignés, comparer BLEU et chrF à conventions de normalisation fixes. Faire évaluer à l’aveugle le sens, la grammaire et les omissions par des utilisateurs qualifiés. Examiner les erreurs exportées localement et protéger les références personnelles.
4. Chronométrer capture, attente de fenêtre, prétraitement, inférence et lecture séparément. Évaluer la prononciation en darija dans plusieurs contextes avec accord préalable pour le transfert du texte à ElevenLabs. Consigner voix, exemples, région linguistique et désaccords.
5. Pour les séquences continues, constituer un jeu distinct avec segmentation, gloses et références de phrases. Étudier CTC ou un encodeur-décodeur et le taux d’erreur sur gloses seulement après cet alignement.

Références techniques complémentaires : [correspondance avec le cours](../COURSE_MAPPING.md), [TensorFlow GPU](https://www.tensorflow.org/install/pip), [NVIDIA WSL](https://docs.nvidia.com/cuda/wsl-user-guide/), [ElevenLabs](https://elevenlabs.io/docs/api-reference/text-to-speech/convert).
