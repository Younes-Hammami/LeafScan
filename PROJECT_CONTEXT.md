# Project context: LeafScan (folder `to_hedi`)

This file describes a project folder you can't see. Treat it as the source of truth about the code. Ask me if you need the exact contents of a file.

## 1. What the project is

LeafScan is a university computer-vision project (ENIS Sfax, Tunisia). It classifies a photo of a plant leaf as healthy or diseased, shows a Grad-CAM heatmap of the regions that drove the decision, and gives treatment advice. User-facing text is in French.

**New goal:** turn it into a tool for **olive farmers**. The first step is replacing the current generic plant dataset with an olive-leaf dataset (section 3.2) and adapting the model, labels and advice to olive diseases.

Environment: Windows 11, Python 3.12, PyTorch, CPU-only inference. There is no `requirements.txt` yet. The code imports torch, torchvision, Pillow, numpy, scikit-learn, matplotlib, seaborn, flask, flask-cors, python-dotenv and opencv-python.

## 2. Folder layout

```
to_hedi/
├── data/data/                      # CURRENT dataset (~1.3 GB, committed to git)
│   ├── Train/Train/{Healthy,Powdery,Rust}/       458 / 430 / 434 images
│   ├── Validation/{Healthy,Powdery,Rust}/        20 / 20 / 20
│   └── Test/Test/{Healthy,Powdery,Rust}/         50 / 50 / 50
├── models/best_cnn_model.pth      # trained weights (state_dict, ~34 MB)
├── results/                       # confusion_matrix.png, training_curves.png
├── notebooks/plant-disease-classification.ipynb   # old Kaggle ResNet34 notebook (reference only)
├── src/
│   ├── train_cnn.py               # MAIN training script
│   ├── predict.py                 # CLI inference (one image -> class + advice)
│   ├── predictTerminal.py         # near-duplicate of predict.py
│   ├── visualise.py               # shows sample images per class
│   └── train_notebook.py          # .py export of the notebook (unused)
└── web/
    ├── server.py                  # Flask API (port 5001)
    ├── gradcam.py                 # Grad-CAM + heatmap overlay -> base64 JPEG
    ├── index.html / script.js / style.css   # "LeafScan" diagnosis web page
    ├── config.js                  # const API_BASE = "http://localhost:5001";
    ├── dashboard.html             # training-results dashboard (Chart.js), loads results.json
    └── style_additions.css        # unused "model toggle" styles
```

## 3. Datasets

### 3.1 Current dataset (being replaced)
Kaggle "Plant Disease Recognition Dataset", 3 classes: **Healthy, Powdery (powdery mildew), Rust**. 1,322 training, 60 validation and 150 test images. The images are large, high-resolution JPGs.

### 3.2 New dataset: Kaggle "Olive Leaf Image Dataset"
- Source: `kaggle.com/datasets/habibulbasher01644/olive-leaf-image-dataset` (zip, ~100 MB)
- 3,400 olive-leaf images collected in Denizli, Turkey
- 3 classes:
  - **Healthy**: no disease symptoms
  - **Olive Peacock Spot**: fungal disease (*Spilocaea oleagina*), dark round spots
  - **Aculus Olearius**: olive gall mite damage, deformation and discoloration
- Plan: unzip it into `to_hedi/data/olive/`. **I haven't checked the folder structure yet.** It probably has train/test folders and may have no validation split. If so, split part of the training set off for validation.

## 4. Model (`src/train_cnn.py`)

A CNN built from scratch (not pre-trained), input 3×128×128:

```
conv_block1: Conv2d(3→32,  k3,p1) → BatchNorm → ReLU → MaxPool2  # 128→64
conv_block2: Conv2d(32→64, k3,p1) → BatchNorm → ReLU → MaxPool2  # 64→32
conv_block3: Conv2d(64→128,k3,p1) → BatchNorm → ReLU → MaxPool2  # 32→16
conv_block4: Conv2d(128→256,k3,p1)→ BatchNorm → ReLU → MaxPool2  # 16→8
classifier : Flatten → Linear(16384→512) → ReLU → Dropout(0.5)
             → Linear(512→128) → ReLU → Dropout(0.3) → Linear(128→3)   # logits
```
About 8.84M trainable parameters (about 95% of them in the first Linear layer).

**Training setup**
- `CATEGORIES = ["Healthy", "Powdery", "Rust"]`. The list order defines the label index and is hard-coded in every file.
- Custom `PlantDataset` reads `root/<class>/*.jpg|jpeg|png`.
- Train augmentation: Resize(128) → horizontal and vertical flips → RandomRotation(20°) → ColorJitter(0.3, 0.3, 0.3) → ToTensor → ImageNet Normalize.
- Val/test: Resize → ToTensor → Normalize.
- CrossEntropyLoss, Adam (lr 1e-3, weight_decay 1e-4), ReduceLROnPlateau(patience 3, factor 0.5), batch 32, 15 epochs.
- Saves the best validation-accuracy checkpoint to `models/best_cnn_model.pth`, then evaluates on the test set, prints a classification report and saves the training curves and confusion matrix as PNGs.

**Results on the current dataset (test set of 150)**: **96% accuracy**.
Confusion matrix (rows are true, columns are predicted, order H/P/R):
```
Healthy  [50,  0,  0]
Powdery  [ 4, 46,  0]
Rust     [ 2,  0, 48]
```
Every error is a diseased leaf predicted as Healthy. Validation accuracy reached 100% and sat above training accuracy because the validation set is only 60 images and dropout/augmentation are active during training.

## 5. Inference and web app

- **`web/server.py` (Flask + CORS)**: redefines `PlantCNN` (a copy of the training class) and loads `../models/best_cnn_model.pth` on CPU.
  - `GET /` returns `{status, model, classes}`.
  - `POST /predict` takes multipart field `image` and returns
    `{predicted, category, confidence, probabilities{class: %}, gradcam_heatmap (base64 JPEG), original_image (base64 JPEG)}`.
  - Grad-CAM target layer: `model.conv_block4[0]` (the last Conv2d).
- **`web/gradcam.py`**: standard Grad-CAM using forward and backward hooks (uses the deprecated `register_backward_hook`). The heatmap is overlaid on the original image with an OpenCV JET colormap at alpha 0.45.
- **`web/index.html` + `script.js`**: upload an image or take one with the camera, then call `/predict`. The page shows a confidence ring, a bar per class, the original image next to the Grad-CAM image, and treatment cards.
  - Class labels, colours and French treatment advice are hard-coded in `script.js`, in the `CATS`, `COLORS` and `INFO` objects.
- **`src/predict.py`**: CLI version with an `ADVICE` dict of French treatment text.
- **`web/dashboard.html`**: renders KPIs, loss/accuracy charts, a confusion matrix and per-class F1 from an uploaded `results.json`, with keys such as `test.accuracy`, `test.best_val_accuracy`, `test.loss`, `config.epochs`, `config.total_params` and `history.train_loss/val_loss/train_acc/val_acc`.

## 6. Known issues
1. `train_cnn.py` never writes the `results.json` the dashboard needs, so the dashboard can't be used.
2. The `PlantCNN` class is copied into 4 files (train, predict, predictTerminal, server). It should live in one shared module.
3. `predict.py` and `predictTerminal.py` load `"best_cnn_model.pth"` relative to the current directory, so they fail unless run from `models/`.
4. `visualise.py` uses the wrong path (`./data/Train/Train`).
5. Class names, colours and advice are hard-coded in several places (train, server, predict, script.js).
6. The notebook (ResNet34, from Kaggle 2021) has bugs: a `require_grad` typo means nothing gets frozen, it applies Softmax before CrossEntropyLoss, and it augments val/test. It's reference material only.
7. `index.html` contains an unused `{{ api_url }}` template placeholder, and `web/__pycache__/` is committed.
8. The 1.3 GB dataset is committed to git. It should be ignored with `.gitignore`.

## 7. What changes for the olive version
- Point the data paths to `data/olive/...` and set the classes to Healthy / Peacock Spot / Aculus Olearius. Create a validation split if the dataset lacks one.
- Retrain, then update the class lists, colours and **olive-specific treatment advice** (in French, for farmers) in `server.py`, `predict.py` and `script.js`.
- Consider moving class metadata (name, label, colour, advice) into one shared config file used by the backend and the frontend.
- Optionally compare against transfer learning (e.g. ResNet/EfficientNet), since 3,400 images is a small dataset.
