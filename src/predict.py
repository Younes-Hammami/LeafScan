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
