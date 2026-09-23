import os
import random
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

# ---------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # dossier to_hedi/
TRAIN_PATH  = os.path.join(BASE_DIR, "data", "data", "Train",      "Train")
VAL_PATH    = os.path.join(BASE_DIR, "data", "data", "Validation")
TEST_PATH   = os.path.join(BASE_DIR, "data", "data", "Test",       "Test")
MODEL_SAVE  = os.path.join(BASE_DIR, "models", "best_cnn_model.pth")

CATEGORIES  = ["Healthy", "Powdery", "Rust"]
NUM_CLASSES = 3           # <- dernière couche : 3 neurones
IMAGE_SIZE  = (128, 128)
BATCH_SIZE  = 32
EPOCHS      = 15
LR          = 1e-3
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")

# ---------------------------------------------
# 2. DATASET CLASS
# ---------------------------------------------
class PlantDataset(Dataset):
    def __init__(self, root_path, categories, transform=None):
        self.samples    = []
        self.transform  = transform
        self.categories = categories

        for label_idx, category in enumerate(categories):
            folder = os.path.join(root_path, category)
            if not os.path.exists(folder):
                print(f"[WARN]  Folder not found: {folder}")
                continue
            for fname in os.listdir(folder):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.samples.append((os.path.join(folder, fname), label_idx))

        random.shuffle(self.samples)
        print(f"[OK] Loaded {len(self.samples)} images from {root_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# ---------------------------------------------
# 3. AUGMENTATION DES DONNÉES
# ---------------------------------------------
# Augmentation appliquée UNIQUEMENT sur le train set
train_transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.RandomHorizontalFlip(p=0.5),        # flip horizontal
    transforms.RandomVerticalFlip(p=0.5),          # flip vertical
    transforms.RandomRotation(degrees=20),         # rotation aléatoire
    transforms.ColorJitter(brightness=0.3,         # variation luminosité
                           contrast=0.3,           # variation contraste
                           saturation=0.3),        # variation saturation
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# Pas d'augmentation sur val/test — seulement normalisation
val_transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# ---------------------------------------------
# 4. DATALOADERS
# ---------------------------------------------
train_dataset = PlantDataset(TRAIN_PATH, CATEGORIES, transform=train_transform)
val_dataset   = PlantDataset(VAL_PATH,   CATEGORIES, transform=val_transform)
test_dataset  = PlantDataset(TEST_PATH,  CATEGORIES, transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)


# ---------------------------------------------
# 5. ARCHITECTURE CNN FROM SCRATCH
# ---------------------------------------------
class PlantCNN(nn.Module):
    def __init__(self, num_classes=3):
        super(PlantCNN, self).__init__()

        # --- Bloc convolutif 1 ---
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),  # 3 canaux RGB -> 32 filtres
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)                           # 128x128 -> 64x64
        )

        # --- Bloc convolutif 2 ---
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)                           # 64x64 -> 32x32
        )

        # --- Bloc convolutif 3 ---
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)                           # 32x32 -> 16x16
        )

        # --- Bloc convolutif 4 ---
        self.conv_block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)                           # 16x16 -> 8x8
        )

        # --- Classifieur fully connected ---
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)   # <- dernière couche : 3 neurones (pas de Softmax ici)
            # Softmax est inclus dans CrossEntropyLoss
        )

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.conv_block4(x)
        x = self.classifier(x)
        return x


model = PlantCNN(num_classes=NUM_CLASSES).to(DEVICE)
print(model)

# Compter les paramètres
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n📦 Total paramètres entraînables : {total_params:,}")


# ---------------------------------------------
# 6. FONCTION DE COÛT + OPTIMISEUR + SCHEDULER
# ---------------------------------------------
# CrossEntropyLoss = fonction de coût pour classification multi-classe
# Elle intègre Softmax + NLLLoss en une seule opération
criterion = nn.CrossEntropyLoss()
optimizer = Adam(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=0.5)


# ---------------------------------------------
# 7. FONCTIONS TRAIN / EVALUATE
# ---------------------------------------------
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return total_loss / total, correct / total, all_preds, all_labels


# ---------------------------------------------
# 8. BOUCLE D'ENTRAÎNEMENT
# ---------------------------------------------
history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
best_val_acc = 0.0

print("\n" + "="*60)
print(f"{'Epoch':^8} {'Train Loss':^12} {'Train Acc':^12} {'Val Loss':^12} {'Val Acc':^12}")
print("="*60)

for epoch in range(1, EPOCHS + 1):
    train_loss, train_acc          = train_one_epoch(model, train_loader, optimizer, criterion)
    val_loss, val_acc, _, _        = evaluate(model, val_loader, criterion)
    scheduler.step(val_loss)

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)

    flag = "  [OK] best" if val_acc > best_val_acc else ""
    print(f"{epoch:^8} {train_loss:^12.4f} {train_acc*100:^11.2f}% {val_loss:^12.4f} {val_acc*100:^11.2f}%{flag}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), MODEL_SAVE)
        print(f"   Modele sauvegarde -> {MODEL_SAVE}")

print("="*60)
print(f"\n[BEST] Meilleure Val Accuracy : {best_val_acc*100:.2f}%")


# ---------------------------------------------
# 9. COURBES D'APPRENTISSAGE
# ---------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
epochs_range = range(1, EPOCHS + 1)

axes[0].plot(epochs_range, history["train_loss"], label="Train", marker="o", color="#E74C3C")
axes[0].plot(epochs_range, history["val_loss"],   label="Validation", marker="o", color="#3498DB")
axes[0].set_title("Loss par Epoch", fontsize=14, fontweight="bold")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(epochs_range, [a*100 for a in history["train_acc"]], label="Train", marker="o", color="#E74C3C")
axes[1].plot(epochs_range, [a*100 for a in history["val_acc"]],   label="Validation", marker="o", color="#3498DB")
axes[1].set_title("Accuracy par Epoch", fontsize=14, fontweight="bold")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy (%)")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "results", "training_curves.png"), dpi=150, bbox_inches="tight")
plt.close()


# ---------------------------------------------
# 10. ÉVALUATION FINALE SUR LE TEST SET
# ---------------------------------------------
model.load_state_dict(torch.load(MODEL_SAVE))
test_loss, test_acc, preds, labels = evaluate(model, test_loader, criterion)

print(f"\n[STATS] Test Accuracy : {test_acc*100:.2f}%")
print(f"[LOSS] Test Loss     : {test_loss:.4f}\n")
print(classification_report(labels, preds, target_names=CATEGORIES))

# Matrice de confusion
cm = confusion_matrix(labels, preds)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
            xticklabels=CATEGORIES, yticklabels=CATEGORIES, ax=ax)
ax.set_title("Matrice de Confusion – Test Set", fontsize=14, fontweight="bold")
ax.set_xlabel("Prédit")
ax.set_ylabel("Réel")
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "results", "confusion_matrix.png"), dpi=150, bbox_inches="tight")
plt.close()
