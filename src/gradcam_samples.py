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
