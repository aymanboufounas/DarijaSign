# Fiche des jeux de données

## Sources proposées

| Dépôt | Version | Vérification dans le cloud |
| --- | --- | --- |
| [Mendeley 23phgyt3mt](https://data.mendeley.com/datasets/23phgyt3mt/1) | 1 | Proxy HTTP 403 sur la page et l’API publique. |
| [Mendeley 85hhbtykrp](https://data.mendeley.com/datasets/85hhbtykrp/1) | 1 | Proxy HTTP 403 sur l’API publique. |

La provenance, les auteurs, les licences, l’inventaire des fichiers, les formats réellement fournis et les signataires doivent être confirmés à partir des dépôts. Les jeux de données resteront absents du manifeste jusqu’à cette vérification. Les vidéos de test créées par Pytest contiennent des formes géométriques générées. Elles n’ont pas de valeur linguistique ou démographique.

## Import depuis le dépôt d’origine

1. Ouvrir la page version 1 dans un navigateur autorisé. Lire la licence de la version et les instructions des auteurs. Si le dépôt demande un accès, utiliser son mécanisme officiel.
2. Télécharger les fichiers vidéo et les annotations publiés. Décompresser les archives localement et conserver la structure. Placer chaque source dans un dossier séparé sous `data/raw/`, par exemple `data/raw/23phgyt3mt-v1/`.
3. Garder la licence et les notes du dépôt avec les données. Construire un CSV normalisé à partir des annotations officielles et vérifier les gloses avec des personnes qualifiées. Les chemins vidéo sont relatifs à `data/raw`. Reprendre les identifiants réels des signataires, en préfixant par source uniquement si les identifiants sont spécifiques au jeu et les personnes sont connues comme distinctes. En cas d’incertitude sur une identité commune, exclure les sources ambiguës de la comparaison combinée.
4. Les formats vidéo importés sont MP4, AVI, MOV et WebM selon les décodeurs OpenCV installés. Une colonne optionnelle `landmark_path` peut référencer un fichier CSV, JSON, NPY ou NPZ. Le manifeste conserve le chemin du fichier. Un schéma de points de repère propre à une source exige un adaptateur avant entraînement.
5. Une colonne optionnelle `condition` permet de décrire une condition observée, par exemple `lumiere-faible`, `fond-charge`, `camera-lointaine`, `occlusion-partielle` ou `rapide`. Pour comparer les conditions de façon contrôlée, enregistrer un protocole et évaluer des partitions de test annotées en suivant ce protocole.
6. Exécuter les commandes ci-dessous, puis vérifier les rejets et l’équilibre de chaque partition.

```text
video_path,sign_id,gloss,arabic_label,darija_label,signer_id,dataset_source,landmark_path,condition
```

Laisser une traduction, un identifiant ou une condition indisponible vide. Une glose et un code de classe doivent être attestés pour entrer dans le manifeste. Quand au moins une identité est connue, les lignes anonymes sont exclues du protocole par signataire, car leur identité pourrait être présente ailleurs. Sans aucune identité, le protocole stratifié par classe mesure les performances par vidéo et présente un risque de fuite entre personnes.

```sh
python -m scripts.download_data 23phgyt3mt
python -m scripts.download_data 85hhbtykrp
python -m scripts.prepare_dataset data/raw/annotations.csv --max-classes 50 --min-samples 5
python -m scripts.analyze_dataset data/manifests/signs.csv
```

Les signatures SHA-256 détectent les copies exactes. Rechercher séparément les mêmes enregistrements recadrés ou réencodés avant de les répartir. Le partage vise 70/15/15 avec toutes les classes dans chaque partition. Avec peu de signataires, la couverture et la séparation des personnes priment sur le ratio exact. La sélection privilégie les classes représentées. Un corpus trop petit ou déséquilibré déclenche une erreur explicite si un partage valide est impossible. Pour l’étude principale, viser 20–50 classes vérifiées.

## Enregistrements locaux

Le consentement est requis avant de conserver une vidéo. La page *Jeux de données* garde le fichier original et écrit `data/raw/recordings/annotations.csv`. Réimporter ce CSV, ou l’intégrer aux annotations examinées, après vérification de la glose et des droits. Pour retirer un échantillon, enlever sa vidéo et sa ligne d’annotations, puis reconstruire le manifeste. Les vidéos, annotations et modèles produits sont exclus de Git par défaut.
