# Project context: LeafScan (folder `to_hedi`)

This file describes a project folder you can't see. Treat it as the source of truth about the code. Ask me if you need the exact contents of a file.

## 1. What the project is

LeafScan is a university computer-vision project (ENIS Sfax, Tunisia) being converted into a tool for **olive farmers**. It classifies a photo of an olive leaf, shows a Grad-CAM heatmap of the regions behind the decision, and gives treatment advice in French.

**Status:**
- **Done:** the training side was rebuilt for olives (dataset, splits, models, training, CLI prediction, Grad-CAM sample grids).
- **Not done:** the web app (`web/`) still uses the old generic plant model (Healthy/Powdery/Rust).
- **No final model trained yet.** Only short test runs, whose outputs were deleted.

Environment: Windows 11, Python 3.12 in `.venv/` at the project root (inside a OneDrive folder), CPU-only (torch 2.14.1+cpu, torchvision 0.29.1). Dependencies are pinned in `requirements.txt`.

## 2. Folder layout

```
to_hedi/
├── config/classes.json        # SINGLE SOURCE of class ids, order, labels, colours, advice
├── data/                      # git-ignored
│   ├── olive/                 # CURRENT dataset
│   │   ├── train/{Healthy,olive_peacock_spot,aculus_olearius}/
│   │   ├── test/{Healthy,olive_peacock_spot,aculus_olearius}/
│   │   └── splits.json        # generated: train/val/test lists + excluded duplicates
│   └── data/{Train,Validation,Test}/   # OLD plant dataset (Healthy/Powdery/Rust), unused
├── models/                    # git-ignored (*.pth)
│   ├── best_cnn_model.pth     # OLD plant model, still used by web/server.py
│   └── best_<model>.pth       # created by training (best_custom.pth, best_efficientnet_b0.pth)
├── results/                   # training curves, confusion matrices, results_<model>.json, Grad-CAM grids
├── src/
│   ├── paths.py               # pathlib paths from project root + load_classes()
│   ├── model.py               # PlantCNN, build_model, get_gradcam_layer, freeze helpers, checkpoints
│   ├── data.py                # LeafDataset, transforms, dedup + leak-free split building
│   ├── train_cnn.py           # training CLI
│   ├── predict.py             # CLI diagnosis of one or more images
│   ├── gradcam.py             # Grad-CAM (register_full_backward_hook) + heatmap overlay
│   ├── gradcam_samples.py     # Grad-CAM grids on test images, one PNG per class
│   ├── visualise.py           # sample images per class -> results/samples_<split>.png
│   └── train_notebook.py      # old Kaggle ResNet34 export, reference only (not runnable as .py)
├── notebooks/plant-disease-classification.ipynb   # old Kaggle notebook, reference only
├── web/                       # NOT YET UPDATED (see section 8)
├── .gitignore                 # data/, *.pth, __pycache__/, *.pyc, .venv/
└── requirements.txt
```
All scripts are run from the project root as `.venv\Scripts\python src\<script>.py`. Paths are resolved from the project root, so they work from any directory.

## 3. Dataset: Kaggle "Olive Leaf Image Dataset"
- Source: `kaggle.com/datasets/habibulbasher01644/olive-leaf-image-dataset`. 3,400 images collected in Denizli, Turkey.
- Every image is **800×600 RGB JPEG** showing one leaf on a plain white or grey background. Extensions are mixed `.jpg` and `.JPG`, so the loader ignores case.
- The original split has train and test only, **no validation**:

| Folder (= class id) | Train | Test |
|---|---|---|
| `Healthy` | 830 | 220 |
| `olive_peacock_spot` | 1,200 | 260 |
| `aculus_olearius` | 690 | 200 |

### Duplicates and leakage (measured with MD5 + perceptual hashes)
- A pair counts as duplicates if the MD5 is identical, or **phash ≤ 2 AND dhash ≤ 4** (64-bit hashes).
- The thresholds were checked by eye. Looser thresholds match *different* leaves because every photo has the same white background.
- **106 of 680 test images also appear in train**: 100 of the 220 Healthy test images, 6 aculus, 0 peacock spot. Most are identical files with the same name in both splits.
- **82 extra copies inside train**, e.g. files named `... - Kopya.jpg` ("Kopya" is Turkish for "copy").
- No real label conflicts.
- **Session bias:** filenames show photo sessions that don't match across splits. Train Healthy is mostly `B-*`, test Healthy mostly `IMG_20190729_*`. Train aculus files were renamed to numbers, while test aculus keeps camera names. Grad-CAM is used to check the model looks at the leaf.

### Splits used for training (`data/olive/splits.json`, built by `src/data.py`)
- Train is deduplicated (one copy per group).
- Test drops every image with a duplicate in train, plus 1 duplicate within test.
- Validation is a **stratified 15% split of the deduplicated train set** (seed 42). Duplicates were merged first, so no leaf is in two splits.
- `splits.json` is rebuilt automatically if the class ids, `val_frac` or `seed` change. `--rebuild-splits` forces it.

| Split | Total | Healthy | Peacock spot | Aculus |
|---|---|---|---|---|
| train | 2,242 | 652 | 1,013 | 577 |
| val | 396 | 115 | 179 | 102 |
| test | 573 | 119 | 260 | 194 |
| excluded | 189 | 82 duplicates in train · 106 test leaks · 1 test duplicate | | |

## 4. Classes: `config/classes.json`
An ordered list, where **the index is the model's output index**:
```json
[{"id": "Healthy", "label_fr": "Feuille saine", "color": "#22c55e", "advice_fr": {...}},
 {"id": "olive_peacock_spot", "label_fr": "Œil de paon (Spilocaea oleagina)", "color": "#f59e0b", "advice_fr": {...}},
 {"id": "aculus_olearius", "label_fr": "Phytopte de l'olivier (Aculus olearius)", "color": "#a855f7", "advice_fr": {...}}]
```
- `id` = the dataset folder name.
- `advice_fr` has the keys `status`, `treatment`, `action`, `prevention`. Main points: copper fungicide for peacock spot, wettable sulfur for the mite.
- **The advice was written without expert review and needs an agronomist's check.**
- Every `src/` script loads the classes from this file.

## 5. Models (`src/model.py`)
- `build_model(name, num_classes, img_size=None, pretrained=True)`:
  - **`custom`** (`PlantCNN`): the original CNN built from scratch. 4 × [Conv3×3 → BN → ReLU → MaxPool2] (32/64/128/256 filters), then Flatten → FC 512 → Dropout 0.5 → FC 128 → Dropout 0.3 → FC K. Default input 128 px (any multiple of 16 works). 8.84M parameters at 128 px.
  - **`efficientnet_b0`**: torchvision with ImageNet weights, `classifier[1]` replaced by Linear(1280 → K). Input 224 px. 4.01M parameters.
- `get_gradcam_layer(model, name)` returns `model.conv_block4[0]` (custom) or `model.features[-1]` (EfficientNet).
- `set_backbone_trainable(model, name, bool)` / `backbone_frozen()` freeze or unfreeze `model.features` (EfficientNet only).
- **Checkpoint format** (`save_checkpoint` / `load_checkpoint`): a dict `{"model_name", "img_size", "class_ids", "state_dict"}`.
  - `load_checkpoint(path)` returns `(model in eval mode, meta)`.
  - It also accepts the old raw-`state_dict` file (`best_cnn_model.pth`), in which case `class_ids` is `None`.
  - `predict.py` and `gradcam_samples.py` refuse a checkpoint whose `class_ids` differ from `classes.json`.
- Preprocessing: square `Resize(img_size)` (the 4:3 image is stretched), then ImageNet normalisation.
- Train augmentation: horizontal and vertical flips, rotation ±20°, ColorJitter(0.3, 0.3, 0.3).

## 6. Training (`src/train_cnn.py`)
```
.venv\Scripts\python src\train_cnn.py --model custom
.venv\Scripts\python src\train_cnn.py --model efficientnet_b0 --epochs 15
```
**Flags:**

| Flag | Default |
|---|---|
| `--model {custom,efficientnet_b0}` | `custom` |
| `--img-size` | 128 custom / 224 EfficientNet |
| `--epochs` | 30 (maximum) |
| `--patience` | 5 |
| `--batch-size` | 32 |
| `--lr` | 1e-3 custom / 1e-4 EfficientNet |
| `--freeze-epochs` | 3 |
| `--head-lr` | 1e-3 |
| `--val-frac` | 0.15 |
| `--seed` | 42 |
| `--rebuild-splits`, `--no-pretrained` | off |

**Behaviour:**
- **Class-weighted CrossEntropyLoss**, with weights N/(K·n_c) from the train split (currently Healthy 1.146, peacock spot 0.738, aculus 1.295).
- Adam with weight decay 1e-4, plus ReduceLROnPlateau (patience = `patience // 2`, factor 0.5).
- **EfficientNet trains in two phases:**
  - Phase 1 (`--freeze-epochs`, default 3): the backbone is frozen and its BatchNorm kept in eval mode; only the classifier trains, at `--head-lr` 1e-3.
  - Phase 2: everything is unfrozen and trained at `--lr` 1e-4 with a new optimizer and scheduler.
  - `--freeze-epochs 0` turns phase 1 off. It's ignored for `custom` and with `--no-pretrained`.
- **Early stopping on validation loss**, active only in phase 2. The checkpoint saved is the epoch with the lowest validation loss across both phases.

**Outputs:**
- `models/best_<model>.pth`
- `results/training_curves_<model>.png` (a dashed line marks the unfreeze) and `results/confusion_matrix_<model>.png`
- `results/results_<model>.json`, which matches `web/dashboard.html`:
  - `categories`
  - `test` {`accuracy` (%), `loss`, `best_val_accuracy` (%), `best_val_loss`, `best_epoch`}
  - `config` {`epochs` (epochs actually run), `batch_size`, `learning_rate`, `image_size` [h, w], `device`, `num_train`, `num_val`, `num_test`, `total_params`, `freeze_epochs`, `head_learning_rate`, …}
  - `history` {`train_loss`, `val_loss`, `train_acc` (%), `val_acc` (%), `lr`, `phase`}
  - `confusion_matrix`
  - `per_class` {id: {`precision`, `recall`, `f1` (%), `support`}}

**Timing on this CPU:** custom ≈ 70 s/epoch; EfficientNet ≈ 4 min/epoch fully unfrozen, less while frozen.

**Test runs before the two-phase schedule existed:** after 1 epoch, EfficientNet (fully fine-tuned at 3e-4) reached 90.4% test accuracy, with every class above 0.85 F1. The custom CNN reached 56% after 1 epoch, which tells you little.

## 7. Inference and explainability (`src/`)
- `predict.py <image> [...] [--checkpoint path]`: prints the class, confidence, probabilities and French advice. It uses `best_efficientnet_b0.pth` by default, otherwise `best_custom.pth`.
- `gradcam.py`:
  - `generate_gradcam(model, tensor, target_layer, target_class=None)` returns `(cam in [0,1], probs, class)`. It uses `register_forward_hook` + `register_full_backward_hook`.
  - `overlay_heatmap(pil_image, cam, alpha=0.45)` returns a PIL image (JET colormap via matplotlib, no OpenCV).
  - Tested to produce the same maps as `web/gradcam.py`.
  - PyTorch quirk: a module that has had a full backward hook can't take an old-style `register_backward_hook` in the same process.
- `gradcam_samples.py --model {custom,efficientnet_b0} [--checkpoint] [--n 10] [--seed 42]`: picks N test images per class from `splits.json` and writes `results/gradcam_<model>_<class>.png`. Each sample shows the original, the overlay, the true and predicted label and the confidence; wrong predictions get a red frame and "✗ ERREUR".

## 8. Left for the web step (`web/` is untouched so far)
1. `web/server.py` still defines its own copy of `PlantCNN`, loads `models/best_cnn_model.pth` (old plant model, 3 classes), and hard-codes `CATEGORIES = ["Healthy","Powdery","Rust"]` and 128 px. It should use `src/model.load_checkpoint` and `config/classes.json`.
2. `web/gradcam.py` uses the deprecated `register_backward_hook` and OpenCV. Replace it with `src/gradcam.py`. The server would then need to base64-encode the PIL overlay itself.
3. `web/script.js` hard-codes `CATS`, `COLORS` and `INFO` (labels and advice) for the old classes. It should fetch them from the API, e.g. a `GET /classes` endpoint serving `classes.json`, or include them in the `/predict` response.
4. `web/dashboard.html` hard-codes `COLORS = {Healthy, Powdery, Rust}`, including in `buildConfusionMatrix`, so olive results load without colours for the disease classes. It should take colours from `classes.json` or from the results JSON.
5. Text and branding still say "Diagnostic de maladies des plantes"; they should be adapted for olive farmers.
6. Minor: `index.html` has an unused `{{ api_url }}` placeholder; `style_additions.css` is unused.

## 9. Git
- `data/`, `*.pth`, `__pycache__/` and `.venv/` are ignored and were removed from the index (commit `bdc7e3a`). The files still exist locally.
- The image datasets are **still in the history** (`.git` ≈ 1.4 GB). No remote is configured yet.
