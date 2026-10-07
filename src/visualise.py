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
