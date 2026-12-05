# Correspondance avec le cours de vision par ordinateur

**Référence indiquée** · Mahmoudi Omayma, *Vision par Ordinateur*, École Supérieure de Technologie de Nador, Université Mohammed Premier.

Le PDF joint dépasse la limite de transfert de 32 Mio de l’environnement. Sa lecture intégrale et l’association aux numéros de page restent à faire. Le tableau ci-dessous reprend les étapes demandées dans le cahier des charges. Chaque ligne indique une correspondance à vérifier dans le PDF. Le signe « à établir » indique une page inconnue.

| Étape | Technique et principe | Implémentation | Page du PDF |
| --- | --- | --- | --- |
| Acquisition | Décoder des images et conserver un temps par image. | `vision/acquisition.py`, `app.py` | À établir |
| Prétraitement | Passer de BGR à RGB, HSV ou gris. Redimensionner et ramener les intensités à [0,1]. | `vision/preprocessing.py` | À établir |
| Prétraitement | Calculer l’histogramme, étirer la plage des intensités ou égaliser leur distribution. | `vision/histograms.py` | À établir |
| Prétraitement | Appliquer un filtre moyenneur, gaussien ou médian selon l’expérience. | `vision/preprocessing.py` | À établir |
| Prétraitement | Appliquer une transformation affine et interpoler par plus proche voisin ou bilinéaire. | `vision/preprocessing.py` | À établir |
| Segmentation | Seuil fixe, Otsu, HSV, croissance de région et contours fermés. | `vision/segmentation.py` | À établir |
| Segmentation | Érosion, dilatation, ouverture et fermeture. | `vision/segmentation.py` | À établir |
| Description | Gradients Sobel et Laplacien, bords de Canny, orientation et géométrie des régions. | `vision/features.py`, `vision/contours.py` | À établir |
| Caractérisation | HOG, moments de Hu, positions relatives et résumé d’un clip. | `vision/features.py` | À établir |
| Apprentissage et reconnaissance | Apprendre une règle de classement puis prédire pour un clip inédit. | `models/training.py`, `models/inference.py` | À établir |
| Évaluation | Comparer les vraies classes aux prédictions à partir d’un jeu de test isolé. | `models/evaluation.py` | À établir |

## Principes mathématiques

**Convolution.** Une image filtrée à la position \((x,y)\) est une somme pondérée des pixels voisins. La convolution discrète s’écrit \((I*K)(x,y)=\sum_{i,j} K(i,j)I(x-i,y-j)\). Les filtres gaussiens et moyenneurs utilisent un noyau symétrique. Le filtre médian choisit la valeur médiane du voisinage.

**Histogramme.** \(h(k)\) compte les pixels de niveau \(k\). Pour une image non constante, l’étirement envoie le minimum vers 0 et le maximum vers 255. L’égalisation utilise la distribution cumulée \(F(k)=\sum_{i\le k} h(i)/N\). En pratique, la première valeur cumulée non nulle est soustraite et la plage restante est remise à l’échelle.

**Filtre gaussien.** Le noyau est proportionnel à \(\exp(-(x^2+y^2)/(2\sigma^2))\), puis normalisé pour que la somme des poids soit égale à 1. Les poids les plus forts sont proches du centre. Le filtrage réduit le bruit et peut atténuer les petits détails.

**Géométrie.** Une transformation affine calcule \(p'=Ap+b\). Le plus proche voisin choisit un seul pixel source. L’interpolation bilinéaire combine quatre pixels avec des poids qui dépendent de la position fractionnaire.

**Otsu.** Pour chaque seuil \(t\), le calcul sépare les pixels en deux groupes. Le seuil retenu maximise \(\omega_0(t)\omega_1(t)(\mu_0(t)-\mu_1(t))^2\), où \(\omega\) représente la proportion du groupe et \(\mu\) sa moyenne. Le modèle fonctionne mieux si les deux groupes d’intensité sont bien séparés.

**Gradients et contours.** Les noyaux de Sobel approximent \(I_x\) et \(I_y\). La norme du gradient est \(\sqrt{I_x^2+I_y^2}\) et son angle est \(\operatorname{atan2}(I_y,I_x)\). Le Laplacien approxime \(I_{xx}+I_{yy}\). Canny amincit les bords et relie les réponses par hystérésis. Les moments calculent le centroïde \((m_{10}/m_{00},m_{01}/m_{00})\) et une orientation. Les sept invariants de Hu résument des aspects de la forme. HOG regroupe des orientations de gradient par cellule.

## Extensions temporelles et apprentissage

Les méthodes ci-dessous sont des choix du projet. Leur présence dans le cours reste à vérifier.

| Méthode | Principe | Implémentation |
| --- | --- | --- |
| Différence d’images | Seuil sur la différence absolue de deux images successives, avec ouverture morphologique. | `vision/optical_flow.py` |
| Flux Lucas–Kanade | Sous une hypothèse de luminosité stable, \(I_xu+I_yv+I_t=0\). Un voisinage autour de chaque point fournit plusieurs équations pour estimer \((u,v)\). | `vision/optical_flow.py` |
| Flux Farnebäck | Un modèle quadratique local estime un déplacement dense entre deux images. | `vision/optical_flow.py` |
| Compensation | Le déplacement médian des points suivis hors du masque donne une translation approximative de la caméra. | `vision/optical_flow.py`, `vision/features.py` |
| Suivi | Associer jusqu’à deux centres, calculer \(v=\Delta p/\Delta t\), puis \(a=\Delta v/\Delta t\). Garder l’ordre temporel et la distance relative. | `vision/tracking.py` |
| CNN | Des noyaux appris extraient des motifs spatiaux. BatchNorm stabilise les activations, ReLU introduit une non-linéarité et le pooling réduit la taille spatiale. | `models/cnn_bilstm.py` |
| LSTM | Des portes apprennent les informations à oublier, écrire et lire. L’état mémoire suit la forme \(c_t=f_t\odot c_{t-1}+i_t\odot\widetilde{c}_t\). Le premier LSTM lit le clip dans les deux sens. | `models/cnn_bilstm.py` |
| GRU | Les portes de mise à jour et de réinitialisation contrôlent la mémoire sur les descripteurs du mouvement. | `models/motion_gru.py` |
| MediaPipe | Comparaison optionnelle par points de repère de mains et de pose. | `vision/landmarks.py` |

Le temps du fichier est utilisé quand OpenCV le fournit. Si nécessaire, l’acquisition reconstruit un temps croissant à partir du FPS. Les vitesses et accélérations sont estimées avant le rééchantillonnage des descripteurs. Le milieu du cadre est le germe par défaut pour la croissance de région. Les contours choisis sont des candidats géométriques. L’éclairage, le contraste du fond, les variations de teintes de peau, les mains jointes, les mouvements de caméra et les occlusions peuvent fausser le masque et échanger les identités suivies.
