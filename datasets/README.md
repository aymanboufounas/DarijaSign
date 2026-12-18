# Registre des données et procédure d’import

Les données externes, consentements et modèles restent hors de Git. Conserver les licences, dates de collecte, références de version, empreintes et décisions de revue sous contrôle local. Ne pas déposer les noms civils dans les fichiers d’entraînement.

## Audit initial

| Ressource | Observation | Décision |
|---|---|---|
| MSL [vidéos v1](https://data.mendeley.com/datasets/85hhbtykrp/1) et [métadonnées v2](https://data.mendeley.com/datasets/85hhbtykrp/2) | Proxy HTTP 403 pour les deux versions | Vérifier sur le portable la correspondance entre versions, les licences, les labels arabes, l’ordre et les unités des 75 points annoncés. Les chiffres de 2 310 vidéos et 2 069 expressions restent à confirmer. |
| [MoSL v1](https://data.mendeley.com/datasets/23phgyt3mt/1) | Proxy HTTP 403 | Vérifier les droits, les 2 199 vidéos et les neuf personnes annoncées. Privilégier pour les signes isolés après contrôle de couverture. |
| [DODa-10K](https://huggingface.co/datasets/MBZUAI-Paris/DODa-10K) | Proxy HTTP 403 | Usage non commercial uniquement, sous réserve de revue de la licence et des colonnes réellement alignées. |
| [DODa](https://github.com/darija-open-dataset/dataset/tree/feb88ff23153283c47d83dd677b432fe0cbac15a) | Git accessible, objet Git LFS de DODa-500K refusé par l’intégration | [Licence](https://github.com/darija-open-dataset/dataset/blob/feb88ff23153283c47d83dd677b432fe0cbac15a/LICENSE) CC BY-NC 4.0, aissam & hamza, 2024. Attribuer, documenter les transformations et exclure tout usage commercial. |
| Collecte locale | Aucune personne enregistrée | Objectif futur de 200 signes × 10 personnes × 10 reprises. Séparer le corpus continu. |

Sur la révision Git ci-dessus, le pointeur LFS annonce 229 170 725 octets et le SHA-256 76bf4df07676eb2ccadd1ed26a7c23ddd633794f6abb8e6c8e05aa93d1fa000a. Le README annonce 48 350 lignes humaines et 452 000 synthétiques dans le JSONL. Ces nombres restent non vérifiés. Séparer les modes doda_human, doda_grounded et exploratory. Comparer un échantillon stratifié avec des évaluateurs bilingues avant toute expérimentation sur des exemples générés. Les exclure de la validation et du test.

Le fichier indépendant sentences/sentences.csv de cette révision est accessible. Son empreinte SHA-256 est f5c001982237b2e0c095db3e0fc2f7e3123cee044762ed1e855e24bfde35d62d. Sur **48 839 lignes** lues en chaînes et débarrassées des espaces externes, il y a 21 champs anglais vides et 77 répétitions exactes au-delà de la première occurrence. Les deux groupes peuvent se recouper. Les colonnes darija, eng et darija_ar comportent respectivement 48 504, 45 606 et 47 858 valeurs distinctes. Ce fichier parallèle darija–anglais n’apporte ni arabe standard ni français ni grammaire signée. Le contrôle structurel ne certifie pas la qualité linguistique.

## Pipeline Windows

Depuis la racine, lancer `pipeline.cmd prepare` pour les deux sources du trajet en direct. Les téléchargements, métadonnées et propositions d’alignement restent dans `data/raw/live-sources`. Vérifier les deux tables `annotations.csv` et `aligned.csv`, les licences et les correspondances. La commande `pipeline.cmd train --reviewed` atteste cette vérification pour les deux tables avant la préparation et l’entraînement sur le portable. La page Web ne demande aucun import.

Si le format de publication n’est pas pris en charge, le pipeline accepte une paire de fichiers déjà vérifiés nommés `data/raw/annotations.csv` et `data/raw/aligned.csv`, selon les contrats ci-dessous. Ces fichiers ont priorité sur le téléchargement et exigent les deux indicateurs de revue par ligne. Conserver les vidéos sous `data/raw`. Puis lancer `pipeline.cmd train`.

## Acquisition contrôlée

Depuis la racine, dans l’environnement activé :

```bash
python -m scripts.audit_sources
python -m scripts.audit_sources --doda data/raw/sentences.csv
python -m scripts.audit_sources --doda data/raw/darija_parallel.jsonl
```

La première commande lit les fiches publiques et échoue explicitement si un accès manque. Comparer avec la fiche officielle avant téléchargement. Une fois autorisé, employer les liens des auteurs ou le téléchargeur fourni pour un fichier HTTPS publié, avec son empreinte vérifiée :

```bash
python -m scripts.download_data 23phgyt3mt --url "$FILE_URL" --output data/raw/mosl.zip --sha256 "$SHA256"
```

Extraire chaque version dans un dossier distinct. Faire correspondre les enregistrements par identifiant stable et vérifier les vidéos, variantes, réencodages et personnes communes avant harmonisation. Ne jamais se baser uniquement sur l’ordre des fichiers ou sur la langue supposée. Les enregistrements locaux exigent un consentement éclairé et révocable, y compris pour le stockage, l’usage pédagogique et l’entraînement envisagé. Faire relire les annotations par des utilisateurs de la langue des signes marocaine.

## Contrats d’entrée

L’API de collecte du serveur de recherche laisse rights_confirmed à faux. Examiner les droits séparément. Pour chaque ligne retenue, reviewed et rights_confirmed doivent être vrais après vérification. Les conditions doivent être décrites sans révéler l’identité. Le champ kind distingue isolated et continuous. Seules les lignes isolated alimentent ce modèle.

```text
video_path,sign_id,gloss,arabic_label,darija_label,signer_id,dataset_source,kind,condition,landmark_path,reviewed,rights_confirmed
```

Les chemins sont relatifs à data/raw. Privilégier un signe par clip de 12 secondes au plus. Les matrices NPY éventuelles doivent avoir trois dimensions, des valeurs finies et trois coordonnées par point. Studio recalcule ses points anatomiques, car les schémas externes peuvent différer. Les étiquettes arabes manquantes empêchent la traduction de la classe. Vérifier les codes réservés no_sign et unknown. Vérifier les fichiers de rejets, les classes et la répartition réelle. Le minimum technique est de cinq vidéos distinctes par classe quand les signataires sont connus. Sans aucune identité, trois vidéos sont acceptées afin de fournir une vidéo à chaque partition. Ces minimums sont insuffisants pour certifier la qualité d’un signe.

L’import de l’archive MSL accepte `text` comme référence arabe et glose. Une glose peut être en arabe. L’identité absente reste vide et `video_ID` ne sert jamais d’identité. Sans aucune identité connue, Studio utilise une partition stratifiée par vidéo, marquée `video_stratified` dans le modèle et l’évaluation. Ce protocole peut partager les mêmes personnes entre partitions. Si toutes les identités sont connues, le protocole reste `signer_independent`. Les identités partiellement renseignées sont refusées par Studio.

Pour le texte, fournir de vraies références alignées. La colonne arabic contient du texte arabe, la cible darija utilise une écriture cohérente choisie lors de la revue. Les écritures latine et arabe peuvent faire l’objet de versions distinctes. Un group_id commun réunit variantes et paraphrases. Un split explicite est conservé et vérifié. Si generation_mode est fourni, seules les lignes human et doda_human sont conservées.

```text
arabic,darija,french,english,source,reviewed,rights_confirmed,group_id
```

```bash
python -m ai.preprocessing.corpus data/raw/annotations.csv mosl --limit 50 --ratios .70 .15 .15
python -m ai.preprocessing.parallel data/raw/aligned.csv parallel
```

CSV, JSON tabulaire et Parquet sont acceptés. La préparation vidéo exporte les trois formats. Le texte exporte le CSV utilisé par Keras. Les partitions sont construites avant ajustement du vocabulaire, par groupe pour le texte et par signataire pour les vidéos lorsque les identités sont disponibles. Une partition impossible impose de réexaminer les données. Ne pas réutiliser le test pour le réglage.
