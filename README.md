# LeafScan — diagnostic des maladies des feuilles par photo

Projet de vision par ordinateur — ENIS Sfax
Wajdi Trichelli · Med Aziz Smieh · Younes Hammami

LeafScan reconnaît la maladie d'une feuille à partir d'une photo, pour **5 cultures** (olivier, pommier, tomate,
vigne, poivron), avec **un seul modèle** EfficientNet-B0 : un tronc partagé et une tête de classification par culture.
Une application web en français permet à l'agriculteur de photographier une feuille et d'obtenir le diagnostic,
une carte Grad-CAM (zones qui ont guidé la décision) et des conseils. Ces conseils sont indicatifs et doivent être
validés par un agronome.

Vidéo de démonstration : [`demo/leafscan_demo.mp4`](demo/leafscan_demo.mp4) (2 min 26, voix off française).

## Démarche en 3 étapes

| Étape | Contenu | Résultat (test) |
|---|---|---|
| 1. Olivier | CNN conçu de zéro vs EfficientNet-B0 pré-entraîné (ImageNet) | CNN 84,3 % · **EfficientNet-B0 94,6 %** |
| 2. Olivier → pommier | Apprentissage continu : ajouter une culture sans oublier la précédente | toutes les méthodes gardent l'olivier à moins de 2 points |
| 3. 5 cultures | Olivier → pommier → tomate → vigne → poivron | **métaplasticité : 94,9 % de moyenne** (meilleure méthode) |

À l'étape 3, un fine-tuning simple fait chuter l'olivier à 80 % et le pommier à 67 % quand on apprend la tomate
(oubli catastrophique). Notre méthode, inspirée de la **métaplasticité** synaptique, mesure l'importance de chaque
poids (information de Fisher) et freine la mise à jour des poids importants pour les cultures déjà apprises.

| Après les 5 cultures (test) | Olivier | Pommier | Tomate | Vigne | Poivron | Moyenne |
|---|---|---|---|---|---|---|
| Fine-tuning simple | 93,2 | 93,0 | 84,3 | 96,8 | 97,0 | 92,9 |
| **Métaplasticité (top 5 %)** | 94,6 | 89,7 | **94,2** | 98,0 | 98,0 | **94,9** |
| Tronc figé | 94,6 | 87,6 | 86,3 | 95,1 | 96,5 | 92,0 |

Limites : une seule graine aléatoire ; les images PlantVillage (tomate, vigne, poivron) sont des photos de
laboratoire, plus faciles que des photos de terrain.

## Datasets

Les images ne sont pas dans le dépôt (environ 1 Go). Elles se téléchargent sur Kaggle :

| Culture | Dataset | Lien | Emplacement attendu |
|---|---|---|---|
| Olivier | Olive Leaf Image Dataset | https://www.kaggle.com/datasets/habibulbasher01644/olive-leaf-image-dataset | `data/olive/train/`, `data/olive/test/` |
| Pommier | Plant Pathology 2020 – FGVC7 (compétition : accepter les règles avant de télécharger) | https://www.kaggle.com/competitions/plant-pathology-2020-fgvc7 | `data/apple/images/`, `data/apple/train.csv` |
| Tomate, vigne, poivron | PlantVillage (dossier `color/`) | https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset | `data/plantvillage/<dossiers de classes>/` |

Les découpages train / validation / test utilisés pour tous les résultats sont figés dans `data/<culture>/splits.json`
(inclus dans le dépôt). Les doublons et quasi-doublons (MD5, hachage perceptuel) et les photos d'une même feuille
sont toujours placés du même côté du découpage, pour éviter toute fuite entre l'entraînement et le test.

## Organisation du dépôt

```
src/            code : données, modèles, entraînement, métaplasticité, Grad-CAM
config/         classes de chaque culture (libellés, couleurs, conseils en français)
data/           splits figés (les images sont à télécharger, voir ci-dessus)
kaggle/         notebooks d'entraînement sur GPU Kaggle (étapes 1, 2 et 3)
notebooks/      notebooks exécutés sur Kaggle, avec leurs sorties
results/        courbes, matrices de confusion, Grad-CAM, résultats JSON (étapes 1, 2, 3)
web/            application agriculteur (Flask + HTML/CSS/JS)
demo/           vidéo de démonstration et scripts qui l'ont produite
tests/          tests unitaires (unittest)
```

## Installation

Python 3.12 :

```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Utilisation

- Étape 1 (olivier) : `python src/train_cnn.py --model efficientnet_b0` (ou `--model custom`)
- Étape 2 (olivier → pommier) : `python src/train_continual.py`
- Étape 3 (5 cultures) : `python src/train_multicrop.py --methods naive meta frozen`
  (exécutée sur Kaggle avec `kaggle/leafscan_multicrop.ipynb`, environ 30 min sur GPU T4)
- Tests : `python -m unittest discover -s tests`
- Application : `python web/server.py`, puis ouvrir http://localhost:5001 (sur le téléphone : l'adresse réseau
  affichée au démarrage). L'application charge le modèle `models/multicrop/meta_top5pct__final.pth`.

Les poids entraînés sont inclus (`models/`), pour vérifier chaque comparaison :

| Étape | Fichier | Modèle |
|---|---|---|
| 1 | `best_custom.pth` | CNN conçu de zéro (84,3 %) |
| 1 | `best_efficientnet_b0.pth` | EfficientNet-B0 olivier (94,6 %), point de départ des étapes 2 et 3 |
| 2 | `continual/naive__best.pth` | Fine-tuning simple |
| 2 | `continual/meta_top1pct__best.pth` | Métaplasticité (top 1 %) |
| 2 | `continual/ewc_x1__best.pth` | EWC |
| 2 | `continual/separate__best.pth` | Modèle pommier séparé |
| 3 | `multicrop/naive__final.pth` | Fine-tuning simple |
| 3 | `multicrop/meta_top5pct__final.pth` | **Métaplasticité (top 5 %) : le modèle de l'application** |
| 3 | `multicrop/frozen__final.pth` | Tronc figé |
