"""
build_continual_zip.py — Crée kaggle/leafscan_continual_code.zip (apprentissage continu olive -> pomme).

Contenu : src/, config/, splits.json (olive), splits_apple.json et models/best_efficientnet_b0.pth
(le modèle olive de départ, ~16 Mo). Aucune image.

Usage : .venv\\Scripts\\python kaggle\\build_continual_zip.py
À relancer après chaque modification du code, puis ré-uploader le zip sur Kaggle.
"""

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "kaggle" / "leafscan_continual_code.zip"
EXTRA = {
    ROOT / "data" / "olive" / "splits.json": "splits.json",
    ROOT / "data" / "apple" / "splits.json": "splits_apple.json",
    ROOT / "models" / "best_efficientnet_b0.pth": "models/best_efficientnet_b0.pth",
}
SKIP_DIRS = {"__pycache__"}
SKIP_SUFFIXES = {".pyc", ".pyo"}


def files_in(folder):
    for p in sorted(folder.rglob("*")):
        if p.is_file() and not (SKIP_DIRS & set(p.parts)) and p.suffix not in SKIP_SUFFIXES:
            yield p


def main():
    missing = [str(p) for p in EXTRA if not p.exists()]
    if missing:
        sys.exit("Fichiers manquants :\n  " + "\n  ".join(missing) +
                 "\n(splits olive : src/train_cnn.py ; splits pomme : src/apple_data.py ; modèle : sortie Kaggle olive)")

    entries = [(p, p.relative_to(ROOT).as_posix()) for d in ("src", "config") for p in files_in(ROOT / d)]
    entries += list(EXTRA.items())
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for src, arc in entries:
            zf.write(src, arc)

    print(f"{OUT}  ({OUT.stat().st_size / 1024 / 1024:.1f} MB, {len(entries)} files)")
    for _, arc in entries:
        print(f"  {arc}")


if __name__ == "__main__":
    main()
