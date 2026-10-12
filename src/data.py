"""
data.py — Dataset, transformations et construction des splits train/val/test.

Le dataset Kaggle "Olive Leaf Image Dataset" contient des doublons :
  - copies identiques ou rafales de la même feuille dans train ;
  - ~15% des images de test présentes aussi dans train (fuite).
build_splits() les détecte (MD5 + hash perceptuel), garde une seule copie par
groupe dans train, retire de test (et val) toute image déjà vue en train, et
crée un split de validation stratifié si le dataset n'en a pas.
Le résultat est mis en cache dans <data_dir>/splits.json.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

IMG_EXTS      = {".jpg", ".jpeg", ".png"}
VAL_DIR_NAMES = ("val", "validation", "Validation")

# Seuils validés visuellement : au-delà, ce sont des feuilles différentes
# photographiées sur le même fond blanc.
PHASH_MAX = 2
DHASH_MAX = 4

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ---------------------------------------------
# DATASET
# ---------------------------------------------
class LeafDataset(Dataset):
    def __init__(self, items, transform=None):
        self.items     = items          # [(Path, label_idx)]
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def build_transforms(img_size, train):
    size = (img_size, img_size)
    if train:   # augmentation uniquement sur le train set
        return transforms.Compose([
            transforms.Resize(size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ---------------------------------------------
# SCAN + HASHES
# ---------------------------------------------
def list_images(split_dir, class_ids):
    """[(chemin relatif posix, label_idx)] trié, pour <split_dir>/<class_id>/*."""
    split_dir = Path(split_dir)
    found = {p.name for p in split_dir.iterdir() if p.is_dir()}
    unknown = found - set(class_ids)
    if unknown:
        raise ValueError(f"{split_dir}: folders {sorted(unknown)} are not in config/classes.json")

    items = []
    for label, cid in enumerate(class_ids):
        folder = split_dir / cid
        if not folder.is_dir():
            print(f"[WARN] Folder not found: {folder}")
            continue
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in IMG_EXTS:
                items.append((p, label))
    return items


def _hashes(paths):
    import imagehash    # seulement pour (re)construire les splits ; inutile si splits.json existe
    md5, ph, dh = [], [], []
    for i, p in enumerate(paths, 1):
        md5.append(hashlib.md5(p.read_bytes()).hexdigest())
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            ph.append(imagehash.phash(rgb).hash.flatten())
            dh.append(imagehash.dhash(rgb).hash.flatten())
        if i % 500 == 0:
            print(f"  hashed {i}/{len(paths)}")
    return md5, np.array(ph), np.array(dh)


def _is_dup(md5_a, ph_a, dh_a, md5_b, ph_b, dh_b):
    """Masque booléen : l'image a est-elle un doublon de chacune des images b ?"""
    exact = np.array([m == md5_a for m in md5_b])
    near = ((ph_b != ph_a).sum(1) <= PHASH_MAX) & ((dh_b != dh_a).sum(1) <= DHASH_MAX)
    return exact | near


def _dedupe(items, md5, ph, dh):
    """Garde la première image (ordre trié) de chaque groupe de doublons."""
    keep, dropped = [], []
    kept_idx = []
    for i in range(len(items)):
        if kept_idx:
            k = np.array(kept_idx)
            mask = _is_dup(md5[i], ph[i], dh[i], [md5[j] for j in k], ph[k], dh[k])
            if mask.any():
                dropped.append((i, int(k[mask][0])))
                continue
        kept_idx.append(i)
        keep.append(i)
    return keep, dropped


def _leaks(items, md5, ph, dh, ref_md5, ref_ph, ref_dh):
    """Indices de items qui ont un doublon dans la référence (train complet)."""
    return [i for i in range(len(items))
            if _is_dup(md5[i], ph[i], dh[i], ref_md5, ref_ph, ref_dh).any()]


# ---------------------------------------------
# SPLITS
# ---------------------------------------------
def build_splits(data_dir, class_ids, val_frac=0.15, seed=42):
    data_dir = Path(data_dir)
    rel = lambda p: p.relative_to(data_dir).as_posix()

    train_all = list_images(data_dir / "train", class_ids)
    test_all  = list_images(data_dir / "test",  class_ids)
    val_dir   = next((data_dir / n for n in VAL_DIR_NAMES if (data_dir / n).is_dir()), None)
    val_all   = list_images(val_dir, class_ids) if val_dir else []

    print(f"Hashing {len(train_all) + len(val_all) + len(test_all)} images (one-time)...")
    tr_md5, tr_ph, tr_dh = _hashes([p for p, _ in train_all])
    te_md5, te_ph, te_dh = _hashes([p for p, _ in test_all])

    excluded = []

    # 1. train : une seule copie par groupe de doublons
    keep, dropped = _dedupe(train_all, tr_md5, tr_ph, tr_dh)
    for i, j in dropped:
        excluded.append({"path": rel(train_all[i][0]), "reason": "duplicate_in_train",
                         "duplicate_of": rel(train_all[j][0])})
    train_pool = [train_all[i] for i in keep]

    # 2. test : retirer les fuites vers train, puis les doublons internes
    leaked = set(_leaks(test_all, te_md5, te_ph, te_dh, tr_md5, tr_ph, tr_dh))
    for i in sorted(leaked):
        excluded.append({"path": rel(test_all[i][0]), "reason": "test_leak_in_train"})
    rest = [i for i in range(len(test_all)) if i not in leaked]
    keep_t, dropped_t = _dedupe([test_all[i] for i in rest], [te_md5[i] for i in rest],
                                te_ph[rest], te_dh[rest])
    for a, b in dropped_t:
        excluded.append({"path": rel(test_all[rest[a]][0]), "reason": "duplicate_in_test",
                         "duplicate_of": rel(test_all[rest[b]][0])})
    test = [test_all[rest[i]] for i in keep_t]

    # 3. validation : dossier existant (sans fuites) ou split stratifié du train dédoublonné
    if val_all:
        va_md5, va_ph, va_dh = _hashes([p for p, _ in val_all])
        leaked_v = set(_leaks(val_all, va_md5, va_ph, va_dh, tr_md5, tr_ph, tr_dh))
        for i in sorted(leaked_v):
            excluded.append({"path": rel(val_all[i][0]), "reason": "val_leak_in_train"})
        val   = [it for i, it in enumerate(val_all) if i not in leaked_v]
        train = train_pool
        val_source = rel(val_dir)
    else:
        # Les doublons étant fusionnés à l'étape 1, chaque feuille n'apparaît
        # que dans un seul des deux splits (split « group-aware »).
        train, val = train_test_split(train_pool, test_size=val_frac, random_state=seed,
                                      stratify=[lbl for _, lbl in train_pool])
        train, val = sorted(train), sorted(val)
        val_source = f"stratified {val_frac:.0%} of deduplicated train (seed={seed})"

    as_list = lambda items: [[rel(p), lbl] for p, lbl in items]
    return {
        "class_ids":  list(class_ids),
        "val_frac":   val_frac,
        "seed":       seed,
        "val_source": val_source,
        "dedup_rule": f"md5 identical OR (phash<={PHASH_MAX} AND dhash<={DHASH_MAX})",
        "train":      as_list(train),
        "val":        as_list(val),
        "test":       as_list(test),
        "excluded":   excluded,
    }


def load_splits(data_dir, class_ids, val_frac=0.15, seed=42, rebuild=False):
    """Charge <data_dir>/splits.json (ou le reconstruit si absent / paramètres différents)."""
    data_dir = Path(data_dir)
    cache = data_dir / "splits.json"
    splits = None
    if cache.exists() and not rebuild:
        splits = json.loads(cache.read_text(encoding="utf-8"))
        if (splits["class_ids"], splits["val_frac"], splits["seed"]) != (list(class_ids), val_frac, seed):
            print("[INFO] splits.json built with other parameters — rebuilding.")
            splits = None
    if splits is None:
        splits = build_splits(data_dir, class_ids, val_frac, seed)
        cache.write_text(json.dumps(splits, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"[OK] Splits saved -> {cache}")

    to_items = lambda rows: [(data_dir / p, lbl) for p, lbl in rows]
    return {k: to_items(splits[k]) for k in ("train", "val", "test")}, splits


def summarize(splits, class_ids):
    from collections import Counter
    print(f"Validation : {splits['val_source']}")
    for k in ("train", "val", "test"):
        c = Counter(lbl for _, lbl in splits[k])
        per = ", ".join(f"{cid}={c[i]}" for i, cid in enumerate(class_ids))
        print(f"  {k:<5} {len(splits[k]):>5}  ({per})")
    reasons = Counter(e["reason"] for e in splits["excluded"])
    print(f"  excluded {len(splits['excluded'])}: {dict(reasons)}")
