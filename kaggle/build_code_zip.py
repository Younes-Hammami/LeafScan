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
