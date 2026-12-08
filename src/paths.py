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

# Apprentissage continu (olive puis pomme) : un fichier de classes par culture.
# L'olive garde config/classes.json, utilisé par le pipeline d'origine.
APPLE_DIR    = ROOT / "data" / "apple"
CONTINUAL_MODELS_DIR  = MODELS_DIR / "continual"
CONTINUAL_RESULTS_DIR = RESULTS_DIR / "continual"
CROP_CLASS_FILES = {
    "olive": CLASSES_FILE,
    "apple": ROOT / "config" / "classes_apple.json",
    "tomato": ROOT / "config" / "classes_tomato.json",
    "grape": ROOT / "config" / "classes_grape.json",
    "pepper": ROOT / "config" / "classes_pepper.json",
}

# Étape 3 (5 cultures) : tomate, vigne et poivron viennent de PlantVillage (un seul dataset).
# Les images sont lues sous data/plantvillage/<dossier de classe d'origine>/ ;
# chaque culture a ses splits figés dans data/<culture>/splits.json.
PLANTVILLAGE_DIR = ROOT / "data" / "plantvillage"
PLANTVILLAGE_LEAF_MAP = ROOT / "config" / "plantvillage_leaf_map.json"
CROP_DATA_DIRS = {crop: ROOT / "data" / crop for crop in ("tomato", "grape", "pepper")}
MULTICROP_MODELS_DIR  = MODELS_DIR / "multicrop"
MULTICROP_RESULTS_DIR = RESULTS_DIR / "multicrop"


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
