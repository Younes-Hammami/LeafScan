"""
predict.py — Prédiction en ligne de commande
Usage : python predict.py chemin/vers/image.jpg
"""

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import sys

# ─────────────────────────────────────────────
# ARCHITECTURE (identique à train_cnn.py)
# ─────────────────────────────────────────────
class PlantCNN(nn.Module):
    def __init__(self, num_classes=3):
        super(PlantCNN, self).__init__()
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2, 2))
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2))
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2))
        self.conv_block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2, 2))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes))

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.conv_block4(x)
        return self.classifier(x)

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
DEVICE     = torch.device("cpu")
CATEGORIES = ["Healthy", "Powdery", "Rust"]

model = PlantCNN(num_classes=3)
model.load_state_dict(torch.load("best_cnn_model.pth", map_location=DEVICE))
model.eval()

# ─────────────────────────────────────────────
# TRANSFORM
# ─────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ─────────────────────────────────────────────
# TREATMENT ADVICE
# ─────────────────────────────────────────────
ADVICE = {
    "Healthy": {
        "status":    "✅ Feuille saine",
        "treatment": "Aucun traitement nécessaire.",
        "action":    "Continuer l'arrosage et la fertilisation normaux."
    },
    "Powdery": {
        "status":    "⚠️  Oïdium détecté (Powdery Mildew)",
        "treatment": "Traiter avec un fongicide soufré ou du bicarbonate de soude dilué.",
        "action":    "Retirer les feuilles très infectées. Améliorer la ventilation."
    },
    "Rust": {
        "status":    "🚨 Rouille fongique détectée (Rust)",
        "treatment": "Appliquer un fongicide à base de triazole ou de mancozèbe.",
        "action":    "Éliminer les feuilles atteintes. Éviter l'arrosage par le dessus."
    }
}

# ─────────────────────────────────────────────
# PREDICT FUNCTION
# ─────────────────────────────────────────────
def predict(image_path: str):
    image  = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs  = model(tensor)
        probs    = torch.softmax(outputs, dim=1)[0]
        pred_idx = probs.argmax().item()

    category   = CATEGORIES[pred_idx]
    confidence = probs[pred_idx].item() * 100

    print("\n" + "="*52)
    print(f"  Image     : {image_path}")
    print(f"  Résultat  : {ADVICE[category]['status']}")
    print(f"  Confiance : {confidence:.1f}%")
    print("-"*52)
    print(f"  Traitement : {ADVICE[category]['treatment']}")
    print(f"  Action     : {ADVICE[category]['action']}")
    print("-"*52)
    print("  Probabilités :")
    for i, cat in enumerate(CATEGORIES):
        bar = "█" * int(probs[i].item() * 30)
        print(f"    {cat:<10} {probs[i].item()*100:5.1f}%  {bar}")
    print("="*52 + "\n")

    return category, confidence

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else input("Chemin de l'image : ").strip()
    predict(path)
