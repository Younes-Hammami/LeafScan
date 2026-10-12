# LeafScan: review and explanation brief

## 0. What I need from you (Claude)

I'm a student at ENIS Sfax (Tunisia). This project was built with an AI coding assistant, and I need to **understand all of it** before presenting it to my professor. You can't see my files, so this document contains everything: the context, the decisions and why they were made, and the **full source code** in the appendix (section 9). Treat the appendix as the source of truth; if the prose and the code disagree, trust the code and tell me.

Please:
1. **Explain the project end to end** in simple terms: data → cleaning → splits → models → training → evaluation → Grad-CAM → Kaggle notebook. Assume I know basic Python and the idea of a neural network, but not the details. Use the concept list in section 5 as a checklist and point to the exact functions in the appendix.
2. **Review the code critically.** Check that it does what this document claims, look for bugs, and assess the open questions in section 6. Rank what you find by importance and say clearly when something is a real bug and when it's a design choice.
3. **Prepare me for my professor.** Answer the questions in section 7 the way I should answer them, and add any others you expect.

Don't invent results: **no final training has been run yet** (section 8). The project text and notebook are in French. Answer me in the language I write to you in.

---

## 1. The project in one paragraph

LeafScan classifies a photo of an **olive leaf** into 3 classes: **Healthy**, **olive peacock spot** (fungus *Spilocaea oleagina*) or **Aculus olearius** (olive bud mite). It shows a **Grad-CAM** heatmap of the parts of the image that drove the decision, and gives treatment advice in French for olive farmers. It started as a generic plant-disease project (Healthy/Powdery/Rust) with a hand-made CNN and a Flask web app. It was converted to olives with a new dataset, rigorous duplicate cleaning, two models (the original CNN and a pretrained EfficientNet-B0), a reproducible training script, and a Kaggle notebook for GPU training. **The web app (`web/`) has not been converted yet** and still uses the old plant model.

## 2. What was done, in order, and why

| Step | What | Why |
|---|---|---|
| 1 | Read the original project (plant CNN, 96% on its test set, Flask + Grad-CAM web page) | Starting point |
| 2 | Chose the Kaggle **Olive Leaf Image Dataset** (3,400 images, Denizli, Turkey) | Target users are olive farmers |
| 3 | **Audited the dataset** before touching code: structure, sizes, exact and near-duplicates | A test set that contains training images gives fake accuracy |
| 4 | Found **106 of 680 test images (15.6%) also in train**, including 100 of the 220 Healthy test images, plus **82 extra copies inside train** | Without cleaning, Healthy test accuracy would be inflated |
| 5 | Refactor: `config/classes.json` as the single source of classes; `src/model.py`, `src/data.py`, `src/paths.py`; pathlib paths; `.gitignore`; `requirements.txt`; deleted the duplicate `predictTerminal.py` | The model class was copied into 4 files; class names were hard-coded everywhere |
| 6 | `train_cnn.py` rewritten: `--model custom|efficientnet_b0`, class-weighted loss, early stopping, dashboard-compatible `results_<model>.json` | Compare a scratch CNN with transfer learning; handle class imbalance; avoid overfitting |
| 7 | Two-phase fine-tuning for EfficientNet (frozen backbone 3 epochs at lr 1e-3, then everything at 1e-4) | Avoid damaging the pretrained features with large gradients from a random new head |
| 8 | `src/gradcam.py` (non-deprecated hook) and `src/gradcam_samples.py` (10 test images per class, errors framed in red) | Check the model looks at the leaf, not the background or lighting |
| 9 | Git: untracked data and weights, then **rewrote history** with git filter-repo (`.git` 1.4 GB → 4.7 MB). Backup at `C:\Users\DELL\to_hedi_git_backup_2026-10-07` | The images were committed and the repo was too big for GitHub |
| 10 | Kaggle: `kaggle/build_code_zip.py`, `kaggle/leafscan_kaggle.ipynb` (French, presentable); GPU auto-detection, `--num-workers 2`, training time recorded | Train on a free GPU and show a clean notebook to the professor |

Every step was tested with short runs of 1–2 epochs (section 8). Their outputs were deleted so they can't be mistaken for real results.

## 3. Data: the facts

- 3,400 JPEGs, all **800×600 RGB**, one leaf on a plain white or grey background. Folder names are the class ids: `Healthy`, `olive_peacock_spot`, `aculus_olearius`. The original split is train (830 / 1,200 / 690) and test (220 / 260 / 200), with **no validation set**.
- **Duplicate rule:** identical MD5, **or** perceptual hashes phash ≤ 2 **and** dhash ≤ 4 (64-bit each).
  - These thresholds were chosen by **looking at sample pairs**. At distance 0–2 the pairs were the same photo or burst shots seconds apart.
  - At distance 4–8 they were *different* leaves that hash alike because every photo has the same white background. A loose threshold would have flagged 1,486 false "duplicate" pairs.
- **Session bias:** filenames show photo sessions that differ between splits.
  - Train Healthy is mostly `B-*` files; test Healthy is mostly `IMG_20190729_*`.
  - All train aculus files were renamed to numbers, while test aculus keeps camera names (`IMG_*`, `DSC_*`).
  - So the test set is partly a different photo session, and a model could learn lighting instead of symptoms. This is why Grad-CAM matters.
- **Final splits** (`data/olive/splits.json`, built once by `src/data.py`, reused everywhere including Kaggle):

| Split | Total | Healthy | Peacock spot | Aculus |
|---|---|---|---|---|
| train | 2,242 | 652 | 1,013 | 577 |
| val (stratified 15% of deduplicated train, seed 42) | 396 | 115 | 179 | 102 |
| test (leaks and duplicates removed) | 573 | 119 | 260 | 194 |
| excluded | 189 | 82 duplicates in train, 106 test leaks, 1 duplicate in test | | |

## 4. How the code fits together

```
config/classes.json ──► paths.load_classes()  (order = model output index)
                              │
data/olive/{train,test}/ ──► data.build_splits() ──► data/olive/splits.json (cache)
                              │                         │
                              ▼                         ▼
                     data.LeafDataset + build_transforms (resize, augment, ImageNet normalise)
                              │
model.build_model("custom"|"efficientnet_b0") ──► train_cnn.py
   - class-weighted CrossEntropyLoss, Adam, ReduceLROnPlateau
   - EfficientNet: phase 1 frozen backbone, phase 2 full fine-tune
   - early stopping on val loss; best checkpoint by val loss
   - test evaluation once, on the best checkpoint
                              │
          models/best_<model>.pth  {model_name, img_size, class_ids, state_dict}
          results/results_<model>.json, training_curves_*.png, confusion_matrix_*.png
                              │
     ┌────────────────────────┼─────────────────────────┐
predict.py (CLI + advice)  gradcam_samples.py (grids)  web/ (NOT updated yet)
```

**Commands** (Windows, project root, `.venv` with Python 3.12 and CPU torch 2.14.1):
```
.venv\Scripts\python src\train_cnn.py --model custom
.venv\Scripts\python src\train_cnn.py --model efficientnet_b0 --epochs 15
.venv\Scripts\python src\gradcam_samples.py --model efficientnet_b0
.venv\Scripts\python src\predict.py path\to\leaf.jpg
.venv\Scripts\python kaggle\build_code_zip.py      # rebuild the Kaggle upload after code changes
```

**Kaggle workflow:**
- Upload `kaggle/leafscan_code.zip` as a dataset (mine is called "olives").
- Import `kaggle/leafscan_kaggle.ipynb` and attach that dataset plus "Olive Leaf Image Dataset".
- Turn on GPU T4 ×2 and Internet (needed for the ImageNet weights), then Save & Run All.
- The notebook finds both inputs under `/kaggle/input`, copies `src/` and `config/` to `/kaggle/working/to_hedi`, symlinks `data/olive/train` and `test` to the read-only dataset, copies `splits.json`, and checks every listed image exists.
- It then runs the same scripts as locally, shows curves, confusion matrices, a comparison table and the Grad-CAM grids, and writes `leafscan_outputs.zip`.

## 5. Concepts to explain to me (checklist)

1. **Data leakage** and why duplicates across train/test inflate accuracy (`data.build_splits`, `_leaks`).
2. **MD5 vs perceptual hashing** (pHash, dHash) and Hamming distance (`data._hashes`, `_is_dup`). Why the thresholds were checked visually.
3. **Stratified split**, and why removing duplicates *before* splitting makes it "group-aware" (`train_test_split(..., stratify=...)`).
4. **Data augmentation**, and why it's applied only to train (`data.build_transforms`).
5. **ImageNet normalisation** (mean and std values) and why it's needed for a pretrained model.
6. **Class imbalance** and the weighted loss N / (K · n_c) (`train_cnn.class_weights`).
7. The **custom CNN** layer by layer: conv, BatchNorm, ReLU, MaxPool, dropout, and why the first Linear layer holds about 95% of the 8.8M parameters (`model.PlantCNN`).
8. **Transfer learning** with EfficientNet-B0: replacing the classifier head (`model.build_model`).
9. **Freezing, then fine-tuning**: why the head is trained first; why the frozen backbone's **BatchNorm is put in eval mode** (`train_one_epoch(frozen_backbone=...)`); why a new optimizer is created at unfreeze.
10. **Adam, learning rate, weight decay, ReduceLROnPlateau.**
11. **Early stopping** on validation loss, patience, and why it only counts in phase 2.
12. **Checkpointing the best epoch**, and why the checkpoint stores model name, image size and class ids (`model.save_checkpoint` / `load_checkpoint`).
13. **Metrics:** accuracy, precision, recall, F1, support, confusion matrix, and why per-class recall matters for farmers (a missed disease costs more than a false alarm).
14. **Grad-CAM:** activations × averaged gradients, ReLU, normalisation; forward and full backward hooks; which layer is used for each model (`gradcam.generate_gradcam`, `model.get_gradcam_layer`).
15. **Reproducibility:** seeds, the cached `splits.json`, pinned `requirements.txt`, results JSON.
16. **Kaggle specifics:** read-only `/kaggle/input`, why symlinks are used instead of copying, why the notebook doesn't install `requirements.txt` (it pins CPU torch), and why Internet is needed.

## 6. Open questions: please review these

These are known trade-offs or possible weaknesses. Tell me which ones matter and what you would change.

1. **Early stopping uses the class-weighted validation loss**, and the reported test loss is weighted too. Is that the right criterion, or should validation use unweighted loss or macro-F1?
2. **Square resize** (`Resize((s, s))`) stretches the 4:3 images. Would resize-then-center-crop or padding be better?
3. **Leakage still possible between train and validation**: burst shots just above the duplicate threshold could land on both sides, making validation optimistic. Test is less affected (different sessions). Is this a real concern here?
4. **Small, noisy evaluation**: test Healthy has only 119 images and validation 396 in total; there is one run with one seed. Should we report confidence intervals or several seeds?
5. **Session/lighting bias**: is the augmentation (flips, rotation ±20°, ColorJitter 0.3) enough? Would RandomResizedCrop, blur or background-related augmentation help?
6. **Custom CNN design**: Flatten + Linear(16384 → 512) is heavy and overfits easily. Would global average pooling be better? It's kept as the original project's model for comparison.
7. **Grad-CAM layer**: for the custom CNN it's the Conv2d *before* BatchNorm/ReLU in the last block (`conv_block4[0]`, kept from the original project). Should it be the block's output instead?
8. **Determinism on GPU**: seeds are set, but cuDNN and DataLoader workers aren't fully deterministic, so results can vary slightly between runs.
9. **ReduceLROnPlateau** patience is `patience // 2` (2 with the default 5), and the scheduler is recreated at unfreeze. Any issue there?
10. **Phase-1 checkpoint**: if phase 2 never beats phase 1, the saved model is the frozen-backbone one. Fine, or should that be reported?
11. **Treatment advice** in `config/classes.json` was written without expert review (copper for peacock spot, wettable sulfur for the mite). It must be checked by an agronomist before farmers see it.
12. **Real-world gap**: every photo is a detached leaf on a white background, from one region. The model hasn't been tested on photos taken in the orchard.
13. **Web app not updated**:
    - `web/server.py` still has its own `PlantCNN`, the old model, the hard-coded old classes, 128 px, and `web/gradcam.py` (deprecated `register_backward_hook`, OpenCV).
    - `web/script.js` and `web/dashboard.html` hard-code the old class names and colours.
    - The plan is to make them use `src/model.load_checkpoint`, `src/gradcam.py` and `config/classes.json`.

## 7. Questions my professor may ask (help me answer)

- Why not just use the Kaggle train/test split as provided?
- How do you know the duplicates are real duplicates and not just similar leaves?
- Why compare a scratch CNN with EfficientNet? What does that comparison show?
- Why a weighted loss? Why not oversampling?
- What exactly does Grad-CAM show? Can it prove the model is right?
- Why freeze the backbone first?
- How would this work on a farmer's phone photo in the field?
- What are the limits of your evaluation?
- How is the class order guaranteed to match between training, prediction and the web app?

## 8. Current status and measured numbers

- **No final training yet.**
  - On Kaggle, the GPU and Internet options are blocked until my account is phone-verified.
  - The fallback is Kaggle CPU (about 1.5–2 h), which would need the EfficientNet weights added to the code dataset because Internet would be off.
- **Short test runs only (CPU, not results):**

| Run | Test accuracy |
|---|---|
| Custom CNN, 1 epoch | 44–56% |
| EfficientNet, 1 epoch fully unfrozen at lr 3e-4 (before the two-phase change) | 90.4% |
| EfficientNet two-phase, 1 frozen + 1 unfrozen epoch | 91.6% (all classes F1 ≥ 0.89) |
| EfficientNet, 1 epoch inside the full notebook test | 89.4% |

- On the 2-epoch EfficientNet, the **Grad-CAM heatmaps were centred on the leaf**, not the background. One peacock-spot leaf without visible spots was predicted as aculus with 85% confidence.
- **Speed on CPU:** custom ≈ 70 s/epoch; EfficientNet ≈ 4 min/epoch unfrozen, ≈ 1.5 min frozen.
- The **full notebook was tested end to end** against a fake `/kaggle/input` layout with 1-epoch training: setup, tables, Grad-CAM grids and export all worked, and `splits.json` was left unchanged.
- **Git:** branch `main`, no remote yet. Main commits:
  - `47965a9`: olive training pipeline
  - `75cb9da`: Kaggle notebook and GPU-ready training
- `PROJECT_CONTEXT.md` in the repo is an older, shorter summary; this document supersedes it.

## 9. Appendix: full source code

The files below are copied verbatim from the repository. Not included:
- `web/`: legacy, not yet converted (see 6.13).
- `src/train_notebook.py` and `notebooks/`: an old Kaggle ResNet34 notebook kept only as reference.
- The notebook's markdown cells, which are French presentation text. Its code cells are included.

### `config/classes.json` (35 lines)

````json
[
  {
    "id": "Healthy",
    "label_fr": "Feuille saine",
    "color": "#22c55e",
    "advice_fr": {
      "status": "Aucune maladie détectée. L'olivier est en bonne santé.",
      "treatment": "Aucun traitement nécessaire.",
      "action": "Poursuivre l'irrigation et la fertilisation habituelles, sans excès d'azote.",
      "prevention": "Tailler pour bien aérer la frondaison et inspecter les feuilles après les périodes humides (automne, printemps)."
    }
  },
  {
    "id": "olive_peacock_spot",
    "label_fr": "Œil de paon (Spilocaea oleagina)",
    "color": "#f59e0b",
    "advice_fr": {
      "status": "Œil de paon détecté : maladie fongique qui forme des taches circulaires sombres et provoque la chute des feuilles.",
      "treatment": "Appliquer un fongicide à base de cuivre (bouillie bordelaise, oxychlorure de cuivre) avant les pluies d'automne puis en fin d'hiver. Respecter la dose indiquée sur l'étiquette.",
      "action": "Ramasser et détruire les feuilles tombées. Tailler les rameaux très atteints.",
      "prevention": "Aérer l'arbre par la taille, éviter l'irrigation par aspersion et limiter les apports d'azote."
    }
  },
  {
    "id": "aculus_olearius",
    "label_fr": "Phytopte de l'olivier (Aculus olearius)",
    "color": "#a855f7",
    "advice_fr": {
      "status": "Dégâts d'acarien (Aculus olearius) détectés : feuilles déformées, décolorées ou argentées.",
      "treatment": "Traiter au soufre mouillable au printemps, au départ de la végétation. Utiliser un acaricide homologué seulement en cas de forte infestation.",
      "action": "Contrôler les jeunes pousses à la loupe. Les jeunes arbres et les pépinières sont les plus sensibles.",
      "prevention": "Préserver les acariens prédateurs en évitant les insecticides à large spectre. Surveiller chaque printemps."
    }
  }
]
````

### `src/paths.py` (26 lines)

````python
"""
paths.py — Chemins du projet (relatifs à la racine) et chargement des classes.
"""

import json
from pathlib import Path

ROOT        = Path(__file__).resolve().parent.parent   # dossier to_hedi/
DATA_DIR    = ROOT / "data" / "olive"
MODELS_DIR  = ROOT / "models"
RESULTS_DIR = ROOT / "results"
CLASSES_FILE = ROOT / "config" / "classes.json"


def load_classes(path=CLASSES_FILE):
    """Liste ordonnée de {id, label_fr, color, advice_fr}. L'ordre = l'index de la classe."""
    with open(path, encoding="utf-8") as f:
        classes = json.load(f)
    ids = [c["id"] for c in classes]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate class ids in {path}: {ids}")
    return classes


def class_ids(classes=None):
    return [c["id"] for c in (classes or load_classes())]
````

### `src/model.py` (123 lines)

````python
"""
model.py — Architectures (CNN from scratch + EfficientNet-B0) et checkpoints.
"""

import torch
import torch.nn as nn
from torchvision import models

MODEL_NAMES      = ("custom", "efficientnet_b0")
DEFAULT_IMG_SIZE = {"custom": 128, "efficientnet_b0": 224}


# ---------------------------------------------
# CNN FROM SCRATCH
# ---------------------------------------------
class PlantCNN(nn.Module):
    def __init__(self, num_classes=3, img_size=128):
        super().__init__()
        if img_size % 16:
            raise ValueError(f"img_size must be a multiple of 16 (4 MaxPool layers), got {img_size}")

        self.conv_block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2, 2))      # S -> S/2
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2))      # -> S/4
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2))     # -> S/8
        self.conv_block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2, 2))     # -> S/16

        feat = img_size // 16
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * feat * feat, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes))      # logits (Softmax inclus dans CrossEntropyLoss)

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.conv_block4(x)
        return self.classifier(x)


# ---------------------------------------------
# FACTORY
# ---------------------------------------------
def build_model(name, num_classes, img_size=None, pretrained=True):
    if name == "custom":
        return PlantCNN(num_classes=num_classes, img_size=img_size or DEFAULT_IMG_SIZE["custom"])

    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features          # 1280
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(f"Unknown model '{name}'. Choices: {MODEL_NAMES}")


def has_pretrained_backbone(name):
    return name == "efficientnet_b0"


def set_backbone_trainable(model, name, trainable):
    """Gèle / dégèle le backbone pré-entraîné (le classifieur reste entraînable)."""
    if not has_pretrained_backbone(name):
        raise ValueError(f"Model '{name}' has no pretrained backbone to freeze")
    for p in model.features.parameters():
        p.requires_grad = trainable


def backbone_frozen(model, name):
    return has_pretrained_backbone(name) and not any(p.requires_grad for p in model.features.parameters())


def get_gradcam_layer(model, name):
    """Dernière couche convolutive, utilisée comme cible du Grad-CAM."""
    if name == "custom":
        return model.conv_block4[0]
    if name == "efficientnet_b0":
        return model.features[-1]           # Conv 1x1 320->1280 + BN + SiLU
    raise ValueError(f"Unknown model '{name}'. Choices: {MODEL_NAMES}")


# ---------------------------------------------
# CHECKPOINTS
# ---------------------------------------------
def save_checkpoint(path, model, name, img_size, class_ids):
    torch.save({
        "model_name": name,
        "img_size":   img_size,
        "class_ids":  list(class_ids),
        "state_dict": model.state_dict(),
    }, path)


def load_checkpoint(path, device="cpu"):
    """
    Retourne (model, meta). meta = {model_name, img_size, class_ids}.
    Accepte aussi un ancien fichier qui ne contient qu'un state_dict (CNN custom 128x128).
    """
    ckpt = torch.load(path, map_location=device)
    if "state_dict" in ckpt:
        meta = {k: ckpt[k] for k in ("model_name", "img_size", "class_ids")}
        state_dict = ckpt["state_dict"]
    else:   # ancien format : state_dict brut de PlantCNN
        state_dict = ckpt
        num_classes = state_dict["classifier.7.weight"].shape[0]
        meta = {"model_name": "custom", "img_size": 128, "class_ids": None,
                "num_classes": num_classes}

    num_classes = len(meta["class_ids"]) if meta["class_ids"] else meta["num_classes"]
    model = build_model(meta["model_name"], num_classes, meta["img_size"], pretrained=False)
    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model, meta
````

### `src/data.py` (234 lines)

````python
"""
data.py — Dataset, transformations et construction des splits train/val/test.

Le dataset Kaggle "Olive Leaf Image Dataset" contient des doublons :
  - copies identiques ou rafales de la même feuille dans train ;
  - ~15% des images de test présentes aussi dans train (fuite).
build_splits() les détecte (MD5 + hash perceptuel), garde une seule copie par
groupe dans train, retire de test (et val) toute image déjà vue en train, et
crée un split de validation stratifié si le dataset n'en a pas.
Le résultat est mis en cache dans <data_dir>/splits.json.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

IMG_EXTS      = {".jpg", ".jpeg", ".png"}
VAL_DIR_NAMES = ("val", "validation", "Validation")

# Seuils validés visuellement : au-delà, ce sont des feuilles différentes
# photographiées sur le même fond blanc.
PHASH_MAX = 2
DHASH_MAX = 4

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ---------------------------------------------
# DATASET
# ---------------------------------------------
class LeafDataset(Dataset):
    def __init__(self, items, transform=None):
        self.items     = items          # [(Path, label_idx)]
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def build_transforms(img_size, train):
    size = (img_size, img_size)
    if train:   # augmentation uniquement sur le train set
        return transforms.Compose([
            transforms.Resize(size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ---------------------------------------------
# SCAN + HASHES
# ---------------------------------------------
def list_images(split_dir, class_ids):
    """[(chemin relatif posix, label_idx)] trié, pour <split_dir>/<class_id>/*."""
    split_dir = Path(split_dir)
    found = {p.name for p in split_dir.iterdir() if p.is_dir()}
    unknown = found - set(class_ids)
    if unknown:
        raise ValueError(f"{split_dir}: folders {sorted(unknown)} are not in config/classes.json")

    items = []
    for label, cid in enumerate(class_ids):
        folder = split_dir / cid
        if not folder.is_dir():
            print(f"[WARN] Folder not found: {folder}")
            continue
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in IMG_EXTS:
                items.append((p, label))
    return items


def _hashes(paths):
    import imagehash    # seulement pour (re)construire les splits ; inutile si splits.json existe
    md5, ph, dh = [], [], []
    for i, p in enumerate(paths, 1):
        md5.append(hashlib.md5(p.read_bytes()).hexdigest())
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            ph.append(imagehash.phash(rgb).hash.flatten())
            dh.append(imagehash.dhash(rgb).hash.flatten())
        if i % 500 == 0:
            print(f"  hashed {i}/{len(paths)}")
    return md5, np.array(ph), np.array(dh)


def _is_dup(md5_a, ph_a, dh_a, md5_b, ph_b, dh_b):
    """Masque booléen : l'image a est-elle un doublon de chacune des images b ?"""
    exact = np.array([m == md5_a for m in md5_b])
    near = ((ph_b != ph_a).sum(1) <= PHASH_MAX) & ((dh_b != dh_a).sum(1) <= DHASH_MAX)
    return exact | near


def _dedupe(items, md5, ph, dh):
    """Garde la première image (ordre trié) de chaque groupe de doublons."""
    keep, dropped = [], []
    kept_idx = []
    for i in range(len(items)):
        if kept_idx:
            k = np.array(kept_idx)
            mask = _is_dup(md5[i], ph[i], dh[i], [md5[j] for j in k], ph[k], dh[k])
            if mask.any():
                dropped.append((i, int(k[mask][0])))
                continue
        kept_idx.append(i)
        keep.append(i)
    return keep, dropped


def _leaks(items, md5, ph, dh, ref_md5, ref_ph, ref_dh):
    """Indices de items qui ont un doublon dans la référence (train complet)."""
    return [i for i in range(len(items))
            if _is_dup(md5[i], ph[i], dh[i], ref_md5, ref_ph, ref_dh).any()]


# ---------------------------------------------
# SPLITS
# ---------------------------------------------
def build_splits(data_dir, class_ids, val_frac=0.15, seed=42):
    data_dir = Path(data_dir)
    rel = lambda p: p.relative_to(data_dir).as_posix()

    train_all = list_images(data_dir / "train", class_ids)
    test_all  = list_images(data_dir / "test",  class_ids)
    val_dir   = next((data_dir / n for n in VAL_DIR_NAMES if (data_dir / n).is_dir()), None)
    val_all   = list_images(val_dir, class_ids) if val_dir else []

    print(f"Hashing {len(train_all) + len(val_all) + len(test_all)} images (one-time)...")
    tr_md5, tr_ph, tr_dh = _hashes([p for p, _ in train_all])
    te_md5, te_ph, te_dh = _hashes([p for p, _ in test_all])

    excluded = []

    # 1. train : une seule copie par groupe de doublons
    keep, dropped = _dedupe(train_all, tr_md5, tr_ph, tr_dh)
    for i, j in dropped:
        excluded.append({"path": rel(train_all[i][0]), "reason": "duplicate_in_train",
                         "duplicate_of": rel(train_all[j][0])})
    train_pool = [train_all[i] for i in keep]

    # 2. test : retirer les fuites vers train, puis les doublons internes
    leaked = set(_leaks(test_all, te_md5, te_ph, te_dh, tr_md5, tr_ph, tr_dh))
    for i in sorted(leaked):
        excluded.append({"path": rel(test_all[i][0]), "reason": "test_leak_in_train"})
    rest = [i for i in range(len(test_all)) if i not in leaked]
    keep_t, dropped_t = _dedupe([test_all[i] for i in rest], [te_md5[i] for i in rest],
                                te_ph[rest], te_dh[rest])
    for a, b in dropped_t:
        excluded.append({"path": rel(test_all[rest[a]][0]), "reason": "duplicate_in_test",
                         "duplicate_of": rel(test_all[rest[b]][0])})
    test = [test_all[rest[i]] for i in keep_t]

    # 3. validation : dossier existant (sans fuites) ou split stratifié du train dédoublonné
    if val_all:
        va_md5, va_ph, va_dh = _hashes([p for p, _ in val_all])
        leaked_v = set(_leaks(val_all, va_md5, va_ph, va_dh, tr_md5, tr_ph, tr_dh))
        for i in sorted(leaked_v):
            excluded.append({"path": rel(val_all[i][0]), "reason": "val_leak_in_train"})
        val   = [it for i, it in enumerate(val_all) if i not in leaked_v]
        train = train_pool
        val_source = rel(val_dir)
    else:
        # Les doublons étant fusionnés à l'étape 1, chaque feuille n'apparaît
        # que dans un seul des deux splits (split « group-aware »).
        train, val = train_test_split(train_pool, test_size=val_frac, random_state=seed,
                                      stratify=[lbl for _, lbl in train_pool])
        train, val = sorted(train), sorted(val)
        val_source = f"stratified {val_frac:.0%} of deduplicated train (seed={seed})"

    as_list = lambda items: [[rel(p), lbl] for p, lbl in items]
    return {
        "class_ids":  list(class_ids),
        "val_frac":   val_frac,
        "seed":       seed,
        "val_source": val_source,
        "dedup_rule": f"md5 identical OR (phash<={PHASH_MAX} AND dhash<={DHASH_MAX})",
        "train":      as_list(train),
        "val":        as_list(val),
        "test":       as_list(test),
        "excluded":   excluded,
    }


def load_splits(data_dir, class_ids, val_frac=0.15, seed=42, rebuild=False):
    """Charge <data_dir>/splits.json (ou le reconstruit si absent / paramètres différents)."""
    data_dir = Path(data_dir)
    cache = data_dir / "splits.json"
    splits = None
    if cache.exists() and not rebuild:
        splits = json.loads(cache.read_text(encoding="utf-8"))
        if (splits["class_ids"], splits["val_frac"], splits["seed"]) != (list(class_ids), val_frac, seed):
            print("[INFO] splits.json built with other parameters — rebuilding.")
            splits = None
    if splits is None:
        splits = build_splits(data_dir, class_ids, val_frac, seed)
        cache.write_text(json.dumps(splits, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"[OK] Splits saved -> {cache}")

    to_items = lambda rows: [(data_dir / p, lbl) for p, lbl in rows]
    return {k: to_items(splits[k]) for k in ("train", "val", "test")}, splits


def summarize(splits, class_ids):
    from collections import Counter
    print(f"Validation : {splits['val_source']}")
    for k in ("train", "val", "test"):
        c = Counter(lbl for _, lbl in splits[k])
        per = ", ".join(f"{cid}={c[i]}" for i, cid in enumerate(class_ids))
        print(f"  {k:<5} {len(splits[k]):>5}  ({per})")
    reasons = Counter(e["reason"] for e in splits["excluded"])
    print(f"  excluded {len(splits['excluded'])}: {dict(reasons)}")
````

### `src/train_cnn.py` (331 lines)

````python
"""
train_cnn.py — Entraînement du classifieur de feuilles d'olivier.

Usage :
  python src/train_cnn.py --model custom
  python src/train_cnn.py --model efficientnet_b0 --epochs 15

EfficientNet-B0 (pré-entraîné) s'entraîne en deux phases :
  1. --freeze-epochs epochs (défaut 3) : backbone gelé, seul le classifieur
     apprend, à --head-lr (défaut 1e-3) ;
  2. tout le réseau est dégelé et fine-tuné à --lr (défaut 1e-4).
L'early stopping sur la val loss n'agit qu'en phase 2.

Sorties :
  models/best_<model>.pth            checkpoint (meilleure val loss)
  results/results_<model>.json       à charger dans web/dashboard.html
  results/training_curves_<model>.png, results/confusion_matrix_<model>.png
"""

import argparse
import json
import random
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from data import LeafDataset, build_transforms, load_splits, summarize
from model import (DEFAULT_IMG_SIZE, MODEL_NAMES, backbone_frozen, build_model, has_pretrained_backbone,
                   load_checkpoint, save_checkpoint, set_backbone_trainable)
from paths import DATA_DIR, MODELS_DIR, RESULTS_DIR, load_classes

DEFAULT_LR = {"custom": 1e-3, "efficientnet_b0": 1e-4}


def parse_args():
    p = argparse.ArgumentParser(description="Train the olive leaf classifier")
    p.add_argument("--model", choices=MODEL_NAMES, default="custom")
    p.add_argument("--img-size", type=int, default=None,
                   help="default: 128 for custom, 224 for efficientnet_b0")
    p.add_argument("--epochs", type=int, default=30, help="maximum epochs (early stopping may stop sooner)")
    p.add_argument("--patience", type=int, default=5, help="early stopping patience on val loss")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=None,
                   help="full-network learning rate. default: 1e-3 custom, 1e-4 efficientnet_b0")
    p.add_argument("--freeze-epochs", type=int, default=3,
                   help="efficientnet_b0: epochs with frozen backbone before fine-tuning (0 disables)")
    p.add_argument("--head-lr", type=float, default=1e-3, help="classifier learning rate while frozen")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes (0 = main process)")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--rebuild-splits", action="store_true", help="recompute data/olive/splits.json")
    p.add_argument("--no-pretrained", action="store_true", help="efficientnet_b0 without ImageNet weights")
    args = p.parse_args()
    args.img_size = args.img_size or DEFAULT_IMG_SIZE[args.model]
    args.lr = args.lr or DEFAULT_LR[args.model]
    # Geler n'a de sens que pour un backbone pré-entraîné
    if not has_pretrained_backbone(args.model) or args.no_pretrained:
        args.freeze_epochs = 0
    if args.freeze_epochs < 0:
        p.error("--freeze-epochs must be >= 0")
    return args


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def class_weights(items, num_classes):
    """Poids inverses de la fréquence : N / (K * n_c)."""
    counts = np.bincount([lbl for _, lbl in items], minlength=num_classes)
    if (counts == 0).any():
        raise ValueError(f"A class has no training images: {counts.tolist()}")
    return torch.tensor(len(items) / (num_classes * counts), dtype=torch.float32)


def make_optimizer(model, lr, patience):
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = Adam(params, lr=lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=max(1, patience // 2), factor=0.5)
    return optimizer, scheduler


def train_one_epoch(model, loader, optimizer, criterion, device, frozen_backbone=None):
    model.train()
    if frozen_backbone is not None:
        frozen_backbone.eval()      # BatchNorm du backbone gelé : statistiques ImageNet inchangées
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_loss += criterion(outputs, labels).item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
    return total_loss / total, correct / total, all_preds, all_labels


def plot_curves(history, path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, key, title, ylabel in [(axes[0], "loss", "Loss par Epoch", "Loss"),
                                   (axes[1], "acc", "Accuracy par Epoch", "Accuracy (%)")]:
        ax.plot(epochs, history[f"train_{key}"], label="Train", marker="o", color="#E74C3C")
        ax.plot(epochs, history[f"val_{key}"], label="Validation", marker="o", color="#3498DB")
        if "full" in history["phase"] and "frozen" in history["phase"]:
            unfreeze = history["phase"].index("full") + 0.5
            ax.axvline(unfreeze, color="grey", linestyle="--", alpha=0.7, label="Dégel du backbone")
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_confusion(cm, labels, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title("Matrice de Confusion – Test Set", fontsize=14, fontweight="bold")
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    sys.stdout.reconfigure(encoding="utf-8")   # accents lisibles même redirigé vers un fichier
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    classes = load_classes()
    ids = [c["id"] for c in classes]
    K = len(ids)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else None
    print(f"Using device: {device}{f' ({gpu_name})' if gpu_name else ''} | model: {args.model} | "
          f"img_size: {args.img_size} | num_workers: {args.num_workers}")

    # ---------- données ----------
    splits, meta = load_splits(args.data_dir, ids, args.val_frac, args.seed, args.rebuild_splits)
    summarize(meta, ids)
    train_tf = build_transforms(args.img_size, train=True)
    eval_tf  = build_transforms(args.img_size, train=False)
    loader = lambda items, tf, shuffle: DataLoader(
        LeafDataset(items, tf), batch_size=args.batch_size, shuffle=shuffle,
        num_workers=args.num_workers, pin_memory=device.type == "cuda")
    train_loader = loader(splits["train"], train_tf, True)
    val_loader   = loader(splits["val"],   eval_tf,  False)
    test_loader  = loader(splits["test"],  eval_tf,  False)

    # ---------- modèle ----------
    model = build_model(args.model, K, args.img_size, pretrained=not args.no_pretrained).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total paramètres entraînables : {total_params:,}")

    weights = class_weights(splits["train"], K)
    print("Class weights : " + ", ".join(f"{c}={w:.3f}" for c, w in zip(ids, weights.tolist())))
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))

    if args.freeze_epochs:
        set_backbone_trainable(model, args.model, False)
        optimizer, scheduler = make_optimizer(model, args.head_lr, args.patience)
        head_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Phase 1 : backbone gelé pendant {args.freeze_epochs} epochs, classifieur seul "
              f"({head_params:,} paramètres) à lr {args.head_lr:g}")
        if args.freeze_epochs >= args.epochs:
            print(f"[WARN] --freeze-epochs ({args.freeze_epochs}) >= --epochs ({args.epochs}) : "
                  f"le backbone ne sera jamais dégelé.")
    else:
        optimizer, scheduler = make_optimizer(model, args.lr, args.patience)

    ckpt_path = MODELS_DIR / f"best_{args.model}.pth"

    # ---------- entraînement + early stopping sur la val loss ----------
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": [], "phase": [],
               "epoch_time_s": []}
    train_start = time.time()
    best_val_loss, best_val_acc, best_epoch, bad_epochs = float("inf"), 0.0, 0, 0

    print("\n" + "=" * 72)
    print(f"{'Epoch':^7} {'Train Loss':^11} {'Train Acc':^10} {'Val Loss':^10} {'Val Acc':^9} {'LR':^9} {'Time':^6}")
    print("=" * 72)
    for epoch in range(1, args.epochs + 1):
        if args.freeze_epochs and epoch == args.freeze_epochs + 1:
            set_backbone_trainable(model, args.model, True)
            optimizer, scheduler = make_optimizer(model, args.lr, args.patience)
            bad_epochs = 0
            print(f"{'-' * 20} Phase 2 : réseau complet dégelé, lr {args.lr:g} {'-' * 20}")

        frozen = backbone_frozen(model, args.model)
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device,
                                                frozen_backbone=model.features if frozen else None)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["train_acc"].append(round(train_acc * 100, 2))
        history["val_acc"].append(round(val_acc * 100, 2))
        history["lr"].append(lr)
        history["phase"].append("frozen" if frozen else "full")
        history["epoch_time_s"].append(round(time.time() - t0, 1))

        improved = val_loss < best_val_loss
        print(f"{epoch:^7} {train_loss:^11.4f} {train_acc*100:^9.2f}% {val_loss:^10.4f} {val_acc*100:^8.2f}% "
              f"{lr:^9.1e} {time.time()-t0:^5.0f}s{'  [OK] best' if improved else ''}")

        if improved:
            best_val_loss, best_val_acc, best_epoch, bad_epochs = val_loss, val_acc, epoch, 0
            save_checkpoint(ckpt_path, model, args.model, args.img_size, ids)
        elif not frozen:    # pas d'early stopping pendant la phase gelée
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping : val loss sans amélioration depuis {args.patience} epochs.")
                break
    training_time = time.time() - train_start
    print("=" * 72)
    print(f"Temps d'entraînement : {training_time/60:.1f} min")
    print(f"[BEST] epoch {best_epoch} | val loss {best_val_loss:.4f} | val acc {best_val_acc*100:.2f}%")
    print(f"Modèle sauvegardé -> {ckpt_path}")

    # ---------- évaluation finale sur le test set ----------
    model, _ = load_checkpoint(ckpt_path, device)
    test_loss, test_acc, preds, labels = evaluate(model, test_loader, criterion, device)
    print(f"\n[STATS] Test Accuracy : {test_acc*100:.2f}%")
    print(f"[LOSS]  Test Loss     : {test_loss:.4f}\n")
    print(classification_report(labels, preds, labels=list(range(K)), target_names=ids, zero_division=0))

    cm = confusion_matrix(labels, preds, labels=list(range(K)))
    prec, rec, f1, support = precision_recall_fscore_support(labels, preds, labels=list(range(K)), zero_division=0)

    plot_curves(history, RESULTS_DIR / f"training_curves_{args.model}.png")
    plot_confusion(cm, [c["label_fr"] for c in classes], RESULTS_DIR / f"confusion_matrix_{args.model}.png")

    # ---------- results.json (format attendu par web/dashboard.html) ----------
    results = {
        "model": args.model,
        "categories": ids,
        "test": {
            "accuracy": round(test_acc * 100, 2),
            "loss": round(test_loss, 4),
            "best_val_accuracy": round(best_val_acc * 100, 2),
            "best_val_loss": round(best_val_loss, 4),
            "best_epoch": best_epoch,
        },
        "config": {
            "model": args.model,
            "epochs": len(history["train_loss"]),
            "max_epochs": args.epochs,
            "early_stopping_patience": args.patience,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "freeze_epochs": args.freeze_epochs,
            "head_learning_rate": args.head_lr if args.freeze_epochs else None,
            "image_size": [args.img_size, args.img_size],
            "device": device.type,
            "gpu_name": gpu_name,
            "num_workers": args.num_workers,
            "training_time_s": round(training_time, 1),
            "num_train": len(splits["train"]),
            "num_val": len(splits["val"]),
            "num_test": len(splits["test"]),
            "num_excluded": len(meta["excluded"]),
            "val_source": meta["val_source"],
            "total_params": total_params,
            "pretrained": args.model != "custom" and not args.no_pretrained,
            "class_weights": [round(w, 4) for w in weights.tolist()],
            "seed": args.seed,
        },
        "history": history,
        "confusion_matrix": cm.tolist(),
        "per_class": {
            cid: {
                "precision": round(float(prec[i]) * 100, 2),
                "recall":    round(float(rec[i]) * 100, 2),
                "f1":        round(float(f1[i]) * 100, 2),
                "support":   int(support[i]),
            } for i, cid in enumerate(ids)
        },
    }
    out = RESULTS_DIR / f"results_{args.model}.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Résultats -> {out}")


if __name__ == "__main__":
    main()
````

### `src/gradcam.py` (57 lines)

````python
"""
gradcam.py — Grad-CAM (Gradient-weighted Class Activation Mapping)
Visualise les zones de la feuille qui influencent la décision du modèle.

Même algorithme que web/gradcam.py, mais avec register_full_backward_hook
(register_backward_hook est obsolète) et un overlay sans OpenCV.
"""

import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image


def generate_gradcam(model, tensor, target_layer, target_class=None):
    """
    tensor : (1, 3, H, W) déjà normalisé.
    target_class : None = classe prédite.
    Retourne (cam [h, w] dans [0, 1], probabilités (K,), classe ciblée).
    """
    activations, gradients = [], []
    fwd = target_layer.register_forward_hook(lambda m, inp, out: activations.append(out.detach()))
    bwd = target_layer.register_full_backward_hook(lambda m, g_in, g_out: gradients.append(g_out[0].detach()))
    try:
        model.eval()
        model.zero_grad()
        with torch.enable_grad():
            logits = model(tensor)
            if target_class is None:
                target_class = int(logits[0].argmax())
            logits[0, target_class].backward()
    finally:
        fwd.remove()
        bwd.remove()

    activation = activations[0][0]                    # (C, h, w)
    gradient   = gradients[0][0]                      # (C, h, w)
    weights    = gradient.mean(dim=(1, 2))            # importance de chaque canal
    cam = torch.relu((weights[:, None, None] * activation).sum(0))

    cam = cam.cpu().numpy().astype(np.float32)
    if cam.max() > cam.min():
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    else:
        cam = np.zeros_like(cam)

    probs = torch.softmax(logits.detach()[0], dim=0).cpu().numpy()
    return cam, probs, target_class


def overlay_heatmap(image, cam, alpha=0.45):
    """Superpose la carte (colormap JET) sur l'image PIL d'origine. Retourne une image PIL."""
    image = image.convert("RGB")
    cam_img = Image.fromarray(np.uint8(255 * cam)).resize(image.size, Image.BILINEAR)
    heat = colormaps["jet"](np.asarray(cam_img) / 255.0)[..., :3] * 255
    blended = (1 - alpha) * np.asarray(image, dtype=np.float32) + alpha * heat
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))
````

### `src/gradcam_samples.py` (132 lines)

````python
"""
gradcam_samples.py — Grilles Grad-CAM sur des images de test, une par classe.

Usage :
  python src/gradcam_samples.py --model efficientnet_b0
  python src/gradcam_samples.py --model custom --n 10 --seed 42

Pour chaque classe : N images de test (tirage fixe) tirées de data/olive/splits.json,
avec l'image d'origine, l'overlay Grad-CAM, la vraie classe, la classe prédite
et la confiance. Les erreurs sont encadrées en rouge.
Sortie : results/gradcam_<model>_<class>.png
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image

from data import build_transforms
from gradcam import generate_gradcam, overlay_heatmap
from model import MODEL_NAMES, get_gradcam_layer, load_checkpoint
from paths import DATA_DIR, MODELS_DIR, RESULTS_DIR, load_classes

OK_COLOR, ERR_COLOR = "#16a34a", "#dc2626"
COLS = 5


def short(label_fr):
    return label_fr.split(" (")[0]


def pick_samples(splits, label, n, seed):
    items = sorted(p for p, lbl in splits["test"] if lbl == label)
    return random.Random(seed).sample(items, min(n, len(items)))


def class_grid(samples, cls, classes, model, layer, transform, title, out, device):
    rows = math.ceil(len(samples) / COLS)
    fig, axes = plt.subplots(rows * 2, COLS, figsize=(COLS * 3.4, rows * 6.2), squeeze=False,
                             layout="constrained")   # réserve la place des titres sur 3 lignes
    for ax in axes.flat:
        ax.axis("off")

    n_ok = 0
    for i, (path, true_idx) in enumerate(samples):
        image = Image.open(path).convert("RGB")
        cam, probs, pred_idx = generate_gradcam(model, transform(image).unsqueeze(0).to(device), layer)
        correct = pred_idx == true_idx
        n_ok += correct
        color = OK_COLOR if correct else ERR_COLOR

        r, c = 2 * (i // COLS), i % COLS
        top, bottom = axes[r][c], axes[r + 1][c]
        top.imshow(image)
        bottom.imshow(overlay_heatmap(image, cam))
        verdict = "✓" if correct else "✗ ERREUR"
        top.set_title(f"{verdict}  {Path(path).name}\n"
                      f"Vrai : {short(classes[true_idx]['label_fr'])}\n"
                      f"Prédit : {short(classes[pred_idx]['label_fr'])} ({probs[pred_idx]*100:.1f}%)",
                      fontsize=9, color=color, fontweight="bold" if not correct else "normal")
        bottom.set_title("Grad-CAM", fontsize=8, color="#555")
        if not correct:     # cadre rouge autour de l'image et de son overlay
            for ax in (top, bottom):
                ax.axis("on")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_edgecolor(ERR_COLOR)
                    spine.set_linewidth(4)

    fig.suptitle(f"{title} — {cls['label_fr']} — {n_ok}/{len(samples)} corrects",
                 fontsize=15, fontweight="bold")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return n_ok


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Grad-CAM sur des images de test")
    p.add_argument("--model", choices=MODEL_NAMES, required=True)
    p.add_argument("--checkpoint", default=None, help="défaut : models/best_<model>.pth")
    p.add_argument("--n", type=int, default=10, help="images par classe")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--out-dir", default=str(RESULTS_DIR))
    args = p.parse_args()

    checkpoint = Path(args.checkpoint or MODELS_DIR / f"best_{args.model}.pth")
    if not checkpoint.exists():
        sys.exit(f"Checkpoint introuvable : {checkpoint}. Lancez d'abord : python src/train_cnn.py --model {args.model}")
    splits_file = Path(args.data_dir) / "splits.json"
    if not splits_file.exists():
        sys.exit(f"{splits_file} introuvable. Lancez d'abord src/train_cnn.py (il crée les splits).")

    classes = load_classes()
    ids = [c["id"] for c in classes]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model, meta = load_checkpoint(checkpoint, device)
    if meta["model_name"] != args.model:
        sys.exit(f"{checkpoint} contient un modèle '{meta['model_name']}', pas '{args.model}'.")
    if meta["class_ids"] != ids:
        sys.exit(f"Classes du modèle {meta['class_ids']} ≠ config/classes.json {ids}.")
    splits = json.loads(splits_file.read_text(encoding="utf-8"))
    if splits["class_ids"] != ids:
        sys.exit(f"Classes de splits.json {splits['class_ids']} ≠ config/classes.json {ids}.")
    splits["test"] = [(str(Path(args.data_dir) / rel), lbl) for rel, lbl in splits["test"]]

    layer = get_gradcam_layer(model, args.model)
    transform = build_transforms(meta["img_size"], train=False)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    title = f"{args.model} ({checkpoint.name})"

    for label, cls in enumerate(classes):
        samples = [(path, label) for path in pick_samples(splits, label, args.n, args.seed)]
        out = out_dir / f"gradcam_{args.model}_{cls['id']}.png"
        n_ok = class_grid(samples, cls, classes, model, layer, transform, title, out, device)
        print(f"{cls['id']:<20} {n_ok}/{len(samples)} corrects -> {out}")


if __name__ == "__main__":
    main()
````

### `src/predict.py` (90 lines)

````python
"""
predict.py — Prédiction en ligne de commande
Usage :
  python src/predict.py chemin/vers/image.jpg [autre.jpg ...]
  python src/predict.py image.jpg --checkpoint models/best_custom.pth
"""

import argparse
import sys

import torch
from PIL import Image

from data import build_transforms
from model import load_checkpoint
from paths import MODELS_DIR, load_classes

DEVICE = torch.device("cpu")


def default_checkpoint():
    for name in ("best_efficientnet_b0.pth", "best_custom.pth"):
        if (MODELS_DIR / name).exists():
            return MODELS_DIR / name
    sys.exit(f"Aucun modèle trouvé dans {MODELS_DIR}. Lancez d'abord : python src/train_cnn.py")


def load(checkpoint):
    classes = load_classes()
    model, meta = load_checkpoint(checkpoint, DEVICE)
    ids = [c["id"] for c in classes]
    if meta["class_ids"] is None:
        sys.exit(f"{checkpoint} est un ancien modèle sans liste de classes (Healthy/Powdery/Rust). "
                 f"Entraînez un modèle olivier : python src/train_cnn.py")
    if meta["class_ids"] != ids:
        sys.exit(f"Le modèle {checkpoint} a été entraîné sur {meta['class_ids']}, "
                 f"mais config/classes.json contient {ids}. Ré-entraînez le modèle.")
    return model, meta, classes


def predict(image_path, model, meta, classes):
    transform = build_transforms(meta["img_size"], train=False)
    image  = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
    pred_idx   = int(probs.argmax().item())
    cls        = classes[pred_idx]
    confidence = probs[pred_idx].item() * 100
    advice     = cls["advice_fr"]

    print("\n" + "=" * 60)
    print(f"  Image      : {image_path}")
    print(f"  Résultat   : {cls['label_fr']}")
    print(f"  Confiance  : {confidence:.1f}%")
    print("-" * 60)
    print(f"  État       : {advice['status']}")
    print(f"  Traitement : {advice['treatment']}")
    print(f"  Action     : {advice['action']}")
    print(f"  Prévention : {advice['prevention']}")
    print("-" * 60)
    print("  Probabilités :")
    for i, c in enumerate(classes):
        bar = "█" * int(probs[i].item() * 30)
        print(f"    {c['label_fr'][:28]:<28} {probs[i].item()*100:5.1f}%  {bar}")
    print("=" * 60 + "\n")

    return cls["id"], confidence


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Diagnostic d'une feuille d'olivier")
    p.add_argument("images", nargs="*", help="chemin(s) d'image")
    p.add_argument("--checkpoint", default=None, help="défaut : models/best_efficientnet_b0.pth ou best_custom.pth")
    args = p.parse_args()

    checkpoint = args.checkpoint or default_checkpoint()
    model, meta, classes = load(checkpoint)
    print(f"Modèle : {checkpoint} ({meta['model_name']}, {meta['img_size']}px)")

    images = args.images or [input("Chemin de l'image : ").strip().strip('"')]
    for path in images:
        predict(path, model, meta, classes)


if __name__ == "__main__":
    main()
````

### `src/visualise.py` (57 lines)

````python
"""
visualise.py — Affiche N images aléatoires par classe.
Usage : python src/visualise.py [--split train|test] [--n 5] [--show]
"""

import argparse
import random

import matplotlib
import matplotlib.pyplot as plt
from PIL import Image

from data import IMG_EXTS
from paths import DATA_DIR, RESULTS_DIR, load_classes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="train")
    p.add_argument("--n", type=int, default=5, help="images par classe")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--show", action="store_true", help="ouvrir aussi une fenêtre")
    args = p.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    random.seed(args.seed)

    classes = load_classes()
    split_dir = DATA_DIR / args.split
    fig, axes = plt.subplots(len(classes), args.n, figsize=(3 * args.n, 3 * len(classes)), squeeze=False)
    fig.suptitle(f"Olive Leaf Dataset ({args.split}) – {args.n} images par catégorie",
                 fontsize=16, fontweight="bold", fontfamily="serif")

    for row, cls in enumerate(classes):
        folder = split_dir / cls["id"]
        files = sorted(f for f in folder.iterdir() if f.suffix.lower() in IMG_EXTS)
        selected = random.sample(files, min(args.n, len(files)))
        for col in range(args.n):
            ax = axes[row][col]
            ax.set_xticks([])
            ax.set_yticks([])
            if col < len(selected):
                ax.imshow(Image.open(selected[col]).convert("RGB"))
            if col == 0:
                ax.set_ylabel(cls["label_fr"], fontsize=11, fontweight="bold", fontfamily="serif")

    plt.tight_layout()
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"samples_{args.split}.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    print(f"Saved -> {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
````

### `kaggle/build_code_zip.py` (45 lines)

````python
"""
build_code_zip.py — Crée kaggle/leafscan_code.zip pour l'upload sur Kaggle.

Contenu : src/, config/ et data/olive/splits.json (à la racine du zip, sous le nom splits.json).
Aucune image, aucun modèle, pas de .venv ni de __pycache__.

Usage : .venv\\Scripts\\python kaggle\\build_code_zip.py
À relancer après chaque modification du code, puis ré-uploader le zip sur Kaggle.
"""

import sys
import zipfile
from pathlib import Path

ROOT   = Path(__file__).resolve().parent.parent
OUT    = ROOT / "kaggle" / "leafscan_code.zip"
SPLITS = ROOT / "data" / "olive" / "splits.json"
SKIP_DIRS = {"__pycache__"}
SKIP_SUFFIXES = {".pyc", ".pyo"}


def files_in(folder):
    for p in sorted(folder.rglob("*")):
        if p.is_file() and not (SKIP_DIRS & set(p.parts)) and p.suffix not in SKIP_SUFFIXES:
            yield p


def main():
    if not SPLITS.exists():
        sys.exit(f"{SPLITS} introuvable. Lancez une fois src/train_cnn.py (ou src/data.py) pour le créer.")

    entries = [(p, p.relative_to(ROOT).as_posix()) for d in ("src", "config") for p in files_in(ROOT / d)]
    entries.append((SPLITS, "splits.json"))

    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for src, arc in entries:
            zf.write(src, arc)

    print(f"{OUT}  ({OUT.stat().st_size / 1024:.0f} KB, {len(entries)} files)")
    for _, arc in entries:
        print(f"  {arc}")


if __name__ == "__main__":
    main()
````

### `.gitignore` (14 lines)

````text
# Data and trained weights (too large for git)
data/
*.pth

# Python
__pycache__/
*.pyc
.venv/

# IDE
.idea/workspace.xml

# Kaggle upload bundle (rebuild with kaggle/build_code_zip.py)
kaggle/*.zip
````

### `requirements.txt` (21 lines)

````text
# Python 3.12. Setup:
#   py -3.12 -m venv .venv
#   .venv\Scripts\python -m pip install -r requirements.txt
# On Windows, torch from PyPI is the CPU build. For an NVIDIA GPU, install torch/torchvision
# from https://pytorch.org/get-started/locally/ first.

# Training / inference
torch==2.14.1
torchvision==0.29.1
numpy==2.5.3
pillow==12.3.0
scikit-learn==1.9.1
matplotlib==3.11.2
seaborn==0.13.2
imagehash==4.3.2

# Web API (web/server.py)
flask==3.1.3
flask-cors==6.0.5
python-dotenv==1.2.4
opencv-python==5.0.0.93
````

### `kaggle/leafscan_kaggle.ipynb`: the 17 code cells, in order

**Cell under « 2. Préparation de l'environnement »**

````python
import os, sys, json, shutil, subprocess, zipfile, time
from pathlib import Path

import torch, torchvision
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image as PILImage
from IPython.display import Image, Markdown, display

print(f"Python      : {sys.version.split()[0]}")
print(f"PyTorch     : {torch.__version__}")
print(f"torchvision : {torchvision.__version__}")

if torch.cuda.is_available():
    major, minor = torch.cuda.get_device_capability(0)
    print(f"GPU         : {torch.cuda.get_device_name(0)} "
          f"(compute capability {major}.{minor}, {torch.cuda.device_count()} GPU)")
    try:
        (torch.ones(1, device="cuda") + 1).item()       # vérifie que ce PyTorch supporte ce GPU
    except Exception as e:
        raise RuntimeError("Ce GPU n'est pas supporté par le PyTorch installé. "
                           "Choisissez Settings → Accelerator → « GPU T4 x2 ».") from e
else:
    print("⚠️  Aucun GPU détecté : l'entraînement tournera sur CPU (très lent). "
          "Activez Settings → Accelerator → « GPU T4 x2 ».")
````

**Cell under « 2. Préparation de l'environnement »**

````python
# Sur Kaggle : /kaggle/input est en lecture seule, /kaggle/working est en écriture.
# (Les variables d'environnement ne servent qu'à tester ce notebook hors de Kaggle.)
INPUT_ROOT   = Path(os.environ.get("LEAFSCAN_INPUT", "/kaggle/input"))
WORKING_ROOT = Path(os.environ.get("LEAFSCAN_WORKING", "/kaggle/working"))
WORK         = WORKING_ROOT / "to_hedi"          # copie de travail du projet
CLASS_IDS    = ["Healthy", "olive_peacock_spot", "aculus_olearius"]
MODELS       = ["custom", "efficientnet_b0"]
MAX_DEPTH    = 6                                  # profondeur de recherche sous /kaggle/input
````

**Cell under « 2. Préparation de l'environnement »**

````python
def walk_dirs(root, max_depth=MAX_DEPTH):
    """Parcourt les dossiers sous root (profondeur limitée), dans un ordre stable."""
    root = Path(root)
    for dirpath, dirnames, _ in os.walk(root, followlinks=True):
        dirnames.sort()
        if len(Path(dirpath).relative_to(root).parts) >= max_depth:
            dirnames[:] = []
        yield Path(dirpath)


def is_olive_dataset(d):
    return all((d / split / c).is_dir() for split in ("train", "test") for c in CLASS_IDS)


def find_dataset_dir(root):
    matches = [d for d in walk_dirs(root) if is_olive_dataset(d)]
    if not matches:
        raise FileNotFoundError(
            f"Aucun dossier sous {root} ne contient train/ et test/ avec les sous-dossiers {CLASS_IDS}. "
            "Ajoutez le dataset « Olive Leaf Image Dataset » (Add Input).")
    if len(matches) > 1:
        print("Plusieurs copies du dataset trouvées, utilisation de la première :", *matches, sep="\n  ")
    return matches[0]


def is_code_dir(d):
    return ((d / "src" / "train_cnn.py").is_file() and (d / "config" / "classes.json").is_file()
            and (d / "splits.json").is_file())


def find_code_dir(root, extract_to):
    """Dossier contenant src/, config/ et splits.json (décompresse leafscan_code.zip si besoin)."""
    for d in walk_dirs(root):
        if is_code_dir(d):
            return d
    zips = sorted(Path(root).rglob("leafscan_code.zip"))
    if zips:
        shutil.rmtree(extract_to, ignore_errors=True)
        with zipfile.ZipFile(zips[0]) as zf:
            zf.extractall(extract_to)
        if is_code_dir(extract_to):
            return extract_to
    raise FileNotFoundError(
        f"Code du projet introuvable sous {root} (src/train_cnn.py + config/classes.json + splits.json). "
        "Ajoutez le dataset Kaggle créé à partir de leafscan_code.zip (Add Input).")


def remove_path(p):
    if p.is_symlink():
        try:
            p.unlink()
        except (IsADirectoryError, PermissionError):   # lien de dossier sous Windows
            os.rmdir(p)
    elif p.is_dir():
        shutil.rmtree(p)
    elif p.exists():
        p.unlink()


def link_or_copy(target, link):
    remove_path(link)
    try:
        os.symlink(target, link, target_is_directory=True)
        return "lien symbolique"
    except OSError:          # Windows sans droits de création de liens ; jamais sur Kaggle (Linux)
        shutil.copytree(target, link)
        return "copie"


def setup_workspace(code_dir, dataset_dir, work):
    """Copie src/ et config/, crée data/olive/ avec train/ et test/ en liens vers le dataset."""
    work.mkdir(parents=True, exist_ok=True)
    for name in ("src", "config"):
        remove_path(work / name)
        shutil.copytree(code_dir / name, work / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    olive = work / "data" / "olive"
    olive.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        how = link_or_copy(dataset_dir / split, olive / split)
        print(f"  data/olive/{split:<5} -> {dataset_dir / split}  ({how})")
    shutil.copy2(code_dir / "splits.json", olive / "splits.json")
    return olive


def verify_splits(olive, work):
    """Vérifie que chaque image listée dans splits.json existe ; arrêt avec un message clair sinon."""
    splits = json.loads((olive / "splits.json").read_text(encoding="utf-8"))
    classes = [c["id"] for c in json.loads((work / "config" / "classes.json").read_text(encoding="utf-8"))]
    if classes != CLASS_IDS or splits["class_ids"] != CLASS_IDS:
        raise ValueError(f"Classes incohérentes : classes.json={classes}, splits.json={splits['class_ids']}, "
                         f"attendu={CLASS_IDS}")
    missing = [rel for k in ("train", "val", "test") for rel, _ in splits[k] if not (olive / rel).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} image(s) de splits.json introuvable(s) dans {olive}, par ex. : {missing[:5]}. "
            "Le dataset Kaggle ne correspond pas à celui utilisé pour créer splits.json.")
    counts = {k: len(splits[k]) for k in ("train", "val", "test")}
    print(f"✓ Les {sum(counts.values())} images de splits.json sont présentes {counts}")
    print(f"✓ Splits réutilisés tels quels (val_frac={splits['val_frac']}, seed={splits['seed']}) : "
          "train_cnn.py ne les recalculera pas.")
    return splits
````

**Cell under « 2. Préparation de l'environnement »**

````python
DATASET_DIR = find_dataset_dir(INPUT_ROOT)
CODE_DIR    = find_code_dir(INPUT_ROOT, WORKING_ROOT / "_leafscan_code")
print(f"Dataset : {DATASET_DIR}")
print(f"Code    : {CODE_DIR}")
print(f"Projet  : {WORK}")

OLIVE  = setup_workspace(CODE_DIR, DATASET_DIR, WORK)
SPLITS = verify_splits(OLIVE, WORK)
CLASSES = json.loads((WORK / "config" / "classes.json").read_text(encoding="utf-8"))
LABELS  = {c["id"]: c["label_fr"] for c in CLASSES}
````

**Cell under « 2. Préparation de l'environnement »**

````python
# EfficientNet-B0 télécharge ses poids ImageNet : Internet doit être activé dans le notebook.
try:
    torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    print("✓ Poids ImageNet d'EfficientNet-B0 disponibles")
except Exception as e:
    raise RuntimeError("Impossible de télécharger les poids d'EfficientNet-B0. "
                       "Activez Internet : Settings → Internet → On (compte Kaggle vérifié par téléphone).") from e


def run(*args):
    """Lance un script du projet (même code qu'en local) et affiche sa sortie en direct."""
    cmd = [sys.executable, *map(str, args)]
    print("$ python", " ".join(cmd[1:]), flush=True)
    t0 = time.time()
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    with subprocess.Popen(cmd, cwd=WORK, env=env, text=True, encoding="utf-8", errors="replace",
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Échec (code {proc.returncode}) : python {' '.join(cmd[1:])}")
    print(f"[terminé en {(time.time() - t0) / 60:.1f} min]")


def show(path, width=None):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    display(Image(filename=str(path), width=width))
````

**Cell under « 3. Dataset »**

````python
def split_table(splits):
    rows = {}
    for k, name in (("train", "Train"), ("val", "Validation"), ("test", "Test")):
        counts = pd.Series([lbl for _, lbl in splits[k]]).value_counts()
        rows[name] = {LABELS[cid]: int(counts.get(i, 0)) for i, cid in enumerate(CLASS_IDS)}
    table = pd.DataFrame(rows).T
    table["Total"] = table.sum(axis=1)
    table.loc["Total"] = table.sum()
    return table

display(Markdown("**Splits utilisés pour l'entraînement** (après nettoyage, section 4) :"))
display(split_table(SPLITS))
````

**Cell under « 3. Dataset »**

````python
# Quelques images d'entraînement par classe (tirage fixe)
import random
N_SHOW = 4
rng = random.Random(0)
fig, axes = plt.subplots(len(CLASS_IDS), N_SHOW, figsize=(3.2 * N_SHOW, 2.6 * len(CLASS_IDS)))
for row, cid in enumerate(CLASS_IDS):
    paths = sorted(rel for rel, lbl in SPLITS["train"] if lbl == row)
    for col, rel in enumerate(rng.sample(paths, N_SHOW)):
        ax = axes[row][col]
        ax.imshow(PILImage.open(OLIVE / rel).convert("RGB"))
        ax.set_xticks([]); ax.set_yticks([])
        if col == 0:
            ax.set_ylabel(LABELS[cid].split(" (")[0], fontsize=11, fontweight="bold")
fig.suptitle("Exemples d'images d'entraînement", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()
````

**Cell under « 4. Nettoyage des doublons »**

````python
excluded = pd.DataFrame(SPLITS["excluded"])
excluded["classe"] = excluded["path"].str.split("/").str[1].map(LABELS)
reasons = {"duplicate_in_train": "Copie supplémentaire dans train",
           "test_leak_in_train": "Image de test déjà présente dans train",
           "duplicate_in_test": "Doublon interne au test"}
table = (excluded.assign(raison=excluded["reason"].map(reasons))
         .pivot_table(index="raison", columns="classe", values="path", aggfunc="count", fill_value=0))
table["Total"] = table.sum(axis=1)
display(Markdown(f"**{len(excluded)} images exclues** :"))
display(table)
````

**Cell under « 6.1 CNN from scratch »**

````python
run("src/train_cnn.py", "--model", "custom", "--num-workers", 2)
````

**Cell under « 6.2 EfficientNet-B0 (transfer learning) »**

````python
run("src/train_cnn.py", "--model", "efficientnet_b0", "--epochs", 15, "--num-workers", 2)
````

**Cell under « 7.1 Courbes d'apprentissage »**

````python
RESULTS = WORK / "results"
NAMES = {"custom": "CNN from scratch", "efficientnet_b0": "EfficientNet-B0"}
for m in MODELS:
    display(Markdown(f"**{NAMES[m]}**"))
    show(RESULTS / f"training_curves_{m}.png", width=950)
````

**Cell under « 7.2 Matrices de confusion (test) »**

````python
fig, axes = plt.subplots(1, len(MODELS), figsize=(14, 6))
for ax, m in zip(axes, MODELS):
    ax.imshow(PILImage.open(RESULTS / f"confusion_matrix_{m}.png"))
    ax.set_title(NAMES[m], fontsize=13, fontweight="bold")
    ax.axis("off")
plt.tight_layout()
plt.show()
````

**Cell under « 7.3 Comparaison des deux modèles »**

````python
R = {m: json.loads((RESULTS / f"results_{m}.json").read_text(encoding="utf-8")) for m in MODELS}

summary = pd.DataFrame({NAMES[m]: {
    "Accuracy test (%)":            r["test"]["accuracy"],
    "Loss test":                    r["test"]["loss"],
    "Accuracy validation (%)":      r["test"]["best_val_accuracy"],
    "Epoch retenue":                r["test"]["best_epoch"],
    "Epochs exécutées":             r["config"]["epochs"],
    "Paramètres entraînables":      f"{r['config']['total_params']:,}".replace(",", " "),
    "Taille d'image":               "×".join(map(str, r["config"]["image_size"])),
    "Temps d'entraînement (min)":   round(r["config"]["training_time_s"] / 60, 1),
    "Matériel":                     r["config"].get("gpu_name") or r["config"]["device"],
} for m, r in R.items()})
display(summary)

metrics = {"precision": "Précision (%)", "recall": "Rappel (%)", "f1": "F1 (%)", "support": "Images"}
per_class = pd.concat({
    NAMES[m]: pd.DataFrame(r["per_class"]).T.rename(index=LABELS)[list(metrics)].rename(columns=metrics)
    for m, r in R.items()}, axis=1)
display(Markdown("**Métriques par classe (test)**"))
display(per_class)
````

**Cell under « 8. Grad-CAM : où le modèle regarde-t-il ? »**

````python
for m in MODELS:
    run("src/gradcam_samples.py", "--model", m)
````

**Cell under « 8. Grad-CAM : où le modèle regarde-t-il ? »**

````python
for m in MODELS:
    display(Markdown(f"### {NAMES[m]}"))
    for cid in CLASS_IDS:
        show(RESULTS / f"gradcam_{m}_{cid}.png", width=1100)
````

**Cell under « 9. Conclusion »**

````python
best = max(MODELS, key=lambda m: R[m]["test"]["accuracy"])
other = next(m for m in MODELS if m != best)
f1 = {m: {LABELS[c]: R[m]["per_class"][c]["f1"] for c in CLASS_IDS} for m in MODELS}
weakest = min(f1[best], key=f1[best].get)
gap = R[best]["test"]["accuracy"] - R[other]["test"]["accuracy"]

display(Markdown(f"""
- Meilleur modèle : **{NAMES[best]}**, avec **{R[best]['test']['accuracy']:.1f} %** d'accuracy sur le test nettoyé
  (contre {R[other]['test']['accuracy']:.1f} % pour {NAMES[other]}, soit {gap:+.1f} points).
- Classe la plus difficile pour {NAMES[best]} : **{weakest}** (F1 = {f1[best][weakest]:.1f} %).
- Entraînement : {R[best]['config']['training_time_s'] / 60:.1f} min pour {NAMES[best]},
  {R[other]['config']['training_time_s'] / 60:.1f} min pour {NAMES[other]}
  ({R[best]['config'].get('gpu_name') or R[best]['config']['device']}).
"""))
````

**Cell under « 10. Export des résultats »**

````python
OUT_ZIP = WORKING_ROOT / "leafscan_outputs.zip"
with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
    for folder in ("models", "results"):
        for p in sorted((WORK / folder).rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(WORK).as_posix())
                print(f"  {p.relative_to(WORK).as_posix():<55} {p.stat().st_size / 1e6:7.2f} Mo")
print(f"\n✓ {OUT_ZIP} ({OUT_ZIP.stat().st_size / 1e6:.1f} Mo)")

# Nettoyage : liens vers le dataset et copie décompressée du code
for split in ("train", "test"):
    remove_path(OLIVE / split)
shutil.rmtree(WORKING_ROOT / "_leafscan_code", ignore_errors=True)
````
