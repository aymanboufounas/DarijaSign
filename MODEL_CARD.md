# Fiche des modèles

## Usage prévu

Reconnaissance de signes isolés appris sur un vocabulaire marocain documenté. La détection automatique d’une suite de signes est expérimentale. L’application renvoie une glose, les libellés disponibles, les temps du geste et les scores.

| Famille | Entrée et traitement | Modèles |
| --- | --- | --- |
| Classique | Statistiques sur les descripteurs HOG, géométrie, mouvement et flux d’un clip. | SVM avec mise à l’échelle, KNN avec mise à l’échelle, forêt aléatoire. |
| RGB temporel | 32 images RGB de 112 × 112, convolutions partagées, moyenne spatiale, BiLSTM 128, LSTM 64, dense 128, dropout et softmax. | CNN–BiLSTM. CNN avec moyenne temporelle prévu pour l’ablation. |
| Mouvement | 32 vecteurs de 92 valeurs, incluant la géométrie de deux régions candidates, les trajectoires, la distance et le flux. | BiGRU 64, GRU 32, dense 64, dropout et softmax. |

Les apprentissages profonds utilisent Adam, l’entropie croisée, des poids de classes équilibrés, une réduction de taux et un arrêt anticipé. Le meilleur point de contrôle minimise la perte de validation. Le service sélectionne ensuite parmi les modèles installés la meilleure macro F1 observée en validation. Comparer uniquement des modèles issus du même protocole avant de les placer ensemble dans `artifacts/models`.

## État des preuves

Aucun modèle de langue des signes marocaine validé. La plateforme démarre en mode sans modèle. Les modèles marqués `--smoke` sont exclus de l’inférence et des mesures affichées. Un test technique sur des formes synthétiques vérifie la chaîne de calcul, l’enregistrement des poids et le calcul des rapports. Les neuf variantes de comparaison ont été exécutées sur 14 clips géométriques synthétiques, avec des séquences de 8 images de 48 × 48 et une époque pour les réseaux. Le rapport local de ce contrôle se trouve sous `data/processed/smoke_benchmark/`. Les deux architectures principales ont aussi terminé un essai séparé avec les dimensions par défaut de 32 × 112 × 112.

Pour une validation réelle, mesurer précision, rappel, exactitude équilibrée, macro F1, F1 par signe, matrice de confusion, top-3, latence et débit, sur le test indépendant. Avec moins de trois classes, le top-k est borné au nombre de classes. Examiner les courbes et les sous-groupes par signataire et par condition observée. Lorsque les conditions ne sont pas annotées, la robustesse correspondante reste inconnue.

## Limites

Un score softmax n’est pas une probabilité calibrée. Pour un déploiement réel, caractériser le rejet sur des gestes inconnus et des périodes sans signe, puis choisir le seuil sur un jeu de validation approprié. Les candidats de contours sont sensibles au fond, à l’éclairage, aux teintes de peau et aux occlusions. Les trajectoires peuvent perdre leur identité lorsque les mains se croisent. Le modèle RGB garde le cadrage du haut du corps si ce dernier est présent dans la vidéo. Le modèle géométrique limite sa représentation à deux régions candidates et aux éléments de mouvement calculés. Une reconnaissance continue fiable exige des données annotées dans le temps et une évaluation spécifique.

Les objets `.joblib` et les fichiers modèle doivent provenir de vos propres expériences ou d’une source de confiance. Ils ne sont pas acceptés via l’interface de téléversement.
