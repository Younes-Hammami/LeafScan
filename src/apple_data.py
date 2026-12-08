"""
apple_data.py — Dataset pomme (Kaggle « Plant Pathology 2020 – FGVC7 ») : splits groupés et cache redimensionné.

Seules les 1 821 images de train.csv sont étiquetées (le test de la compétition n'a pas d'étiquettes),
donc train / val / test sont tous tirés de train.csv.

Doublons : ce sont des rafales (même feuille, cadrage légèrement différent). Contrairement à l'olive,
on ne supprime pas les copies : on les **groupe**, et un groupe va entièrement dans un seul split.
Une fausse détection ne coûte donc rien (deux feuilles différentes restent dans le même split), ce qui
permet une règle large, validée visuellement : MD5 identique OU (pHash <= 14 ET dHash <= 14).
Un groupe dont les étiquettes se contredisent est exclu.

Split : StratifiedGroupKFold en 20 plis (seed 42) -> 3 plis test, 3 plis val, 14 plis train (15/15/70 %).
Résultat figé dans data/apple/splits.json (chemins relatifs à data/apple/).

Usage :
  python src/apple_data.py                      # construit (ou vérifie) data/apple/splits.json
  python src/apple_data.py --cache DIR          # crée aussi des copies redimensionnées (max 512 px)
"""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from paths import APPLE_DIR, CROP_CLASS_FILES, load_classes

PHASH_MAX, DHASH_MAX = 14, 14
N_FOLDS, TEST_FOLDS, VAL_FOLDS = 20, 3, 3
HASH_SIZE = 512          # décodage JPEG réduit (draft) : 10x plus rapide, sans effet sur des hashes 8x8
CACHE_MAX_SIDE = 512


def apple_class_ids():
    return [c["id"] for c in load_classes(CROP_CLASS_FILES["apple"])]


def read_labels(data_dir, class_ids):
    """{image_id: label_idx} depuis train.csv (colonnes one-hot healthy, multiple_diseases, rust, scab)."""
    labels = {}
    with open(Path(data_dir) / "train.csv", newline="") as f:
        for row in csv.DictReader(f):
            onehot = [int(row[c]) for c in class_ids]
            if sum(onehot) != 1:
                raise ValueError(f"{row['image_id']}: one-hot invalide {onehot}")
            labels[row["image_id"]] = onehot.index(1)
    return labels


def _hashes(paths):
    import imagehash
    md5, ph, dh = [], [], []
    for i, p in enumerate(paths, 1):
        md5.append(hashlib.md5(p.read_bytes()).hexdigest())
        with Image.open(p) as im:
            im.draft("RGB", (HASH_SIZE, HASH_SIZE))
            rgb = im.convert("RGB")
            ph.append(imagehash.phash(rgb).hash.flatten())
            dh.append(imagehash.dhash(rgb).hash.flatten())
        if i % 500 == 0:
            print(f"  hashed {i}/{len(paths)}", flush=True)
    return md5, np.array(ph), np.array(dh)


def duplicate_groups(md5, ph, dh):
    """Union-find : composante connexe de chaque image selon la règle de doublon."""
    n = len(md5)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    md5 = np.array(md5)
    for i in range(n - 1):
        near = ((ph[i + 1:] != ph[i]).sum(1) <= PHASH_MAX) & ((dh[i + 1:] != dh[i]).sum(1) <= DHASH_MAX)
        for j in np.nonzero(near | (md5[i + 1:] == md5[i]))[0] + i + 1:
            parent[find(i)] = find(int(j))
    return [find(i) for i in range(n)]


def build_apple_splits(data_dir=APPLE_DIR, class_ids=None, seed=42):
    data_dir = Path(data_dir)
    class_ids = class_ids or apple_class_ids()
    labels = read_labels(data_dir, class_ids)
    ids = sorted(labels, key=lambda s: int(s.split("_")[1]))
    rels = [f"images/{i}.jpg" for i in ids]
    print(f"Hashing {len(ids)} labelled apple images (one-time)...")
    md5, ph, dh = _hashes([data_dir / r for r in rels])
    groups = duplicate_groups(md5, ph, dh)

    members = defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)
    conflicting = {g for g, v in members.items() if len({labels[ids[i]] for i in v}) > 1}
    excluded = [{"path": rels[i], "reason": "conflicting_labels_in_duplicate_group",
                 "label": class_ids[labels[ids[i]]]}
                for g in sorted(conflicting) for i in members[g]]
    dup_groups = [[rels[i] for i in v] for g, v in sorted(members.items()) if len(v) > 1 and g not in conflicting]

    keep = [i for i in range(len(ids)) if groups[i] not in conflicting]
    y = np.array([labels[ids[i]] for i in keep])
    g = np.array([groups[i] for i in keep])
    fold = np.empty(len(keep), dtype=int)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for f, (_, te) in enumerate(sgkf.split(np.zeros(len(keep)), y, g)):
        fold[te] = f
    which = np.where(fold < TEST_FOLDS, "test", np.where(fold < TEST_FOLDS + VAL_FOLDS, "val", "train"))

    out = {k: [[rels[keep[j]], int(y[j])] for j in np.nonzero(which == k)[0]] for k in ("train", "val", "test")}
    for k in out:   # aucune fuite de groupe entre splits
        others = {int(g[j]) for j in np.nonzero(which != k)[0]}
        assert not ({int(g[j]) for j in np.nonzero(which == k)[0]} & others), f"group leak in {k}"
    return {
        "dataset": "Plant Pathology 2020 - FGVC7 (train.csv, labelled images only)",
        "class_ids": list(class_ids),
        "seed": seed,
        "split_rule": f"StratifiedGroupKFold(n_splits={N_FOLDS}, shuffle=True): "
                      f"{TEST_FOLDS} folds test, {VAL_FOLDS} folds val, rest train",
        "dedup_rule": f"group if md5 identical OR (phash<={PHASH_MAX} AND dhash<={DHASH_MAX}), "
                      f"hashes on JPEG draft decode at {HASH_SIZE}px",
        "duplicate_groups": dup_groups,
        **out,
        "excluded": excluded,
    }


def load_apple_splits(data_dir=APPLE_DIR, image_root=None, class_ids=None, seed=42, rebuild=False):
    """
    Charge data/apple/splits.json (le construit s'il manque).
    image_root : dossier où lire les images (par défaut data_dir ; ex. un cache redimensionné).
    Retourne ({train, val, test: [(Path, label)]}, meta).
    """
    data_dir = Path(data_dir)
    class_ids = class_ids or apple_class_ids()
    cache = data_dir / "splits.json"
    meta = None
    if cache.exists() and not rebuild:
        meta = json.loads(cache.read_text(encoding="utf-8"))
        if (meta["class_ids"], meta["seed"]) != (list(class_ids), seed):
            print("[INFO] apple splits.json built with other parameters — rebuilding.")
            meta = None
    if meta is None:
        meta = build_apple_splits(data_dir, class_ids, seed)
        cache.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"[OK] Apple splits saved -> {cache}")
    root = Path(image_root or data_dir)
    return {k: [(root / rel, lbl) for rel, lbl in meta[k]] for k in ("train", "val", "test")}, meta


def make_resized_cache(meta, src_root, dst_root, max_side=CACHE_MAX_SIDE):
    """
    Copies JPEG redimensionnées (côté max = max_side, proportions gardées) des images des splits.
    Les photos font 2048x1365 : les décoder à chaque epoch serait le goulot d'étranglement.
    Les transformations redimensionnent ensuite en 224x224 comme pour l'olive.
    """
    src_root, dst_root = Path(src_root), Path(dst_root)
    rels = [rel for k in ("train", "val", "test") for rel, _ in meta[k]]
    done = 0
    for rel in rels:
        dst = dst_root / rel
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src_root / rel) as im:
            im.draft("RGB", (max_side, max_side))
            im = im.convert("RGB")
            im.thumbnail((max_side, max_side), Image.BICUBIC)
            im.save(dst, quality=95)
        done += 1
    print(f"Resized cache: {done} new, {len(rels) - done} already present -> {dst_root}")
    return dst_root


def summarize_apple(meta):
    ids = meta["class_ids"]
    for k in ("train", "val", "test"):
        c = Counter(lbl for _, lbl in meta[k])
        print(f"  {k:<5} {len(meta[k]):>5}  (" + ", ".join(f"{cid}={c[i]}" for i, cid in enumerate(ids)) + ")")
    print(f"  duplicate groups kept together: {len(meta['duplicate_groups'])} | "
          f"excluded: {[e['path'] for e in meta['excluded']]}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Build / check the apple splits")
    p.add_argument("--data-dir", default=str(APPLE_DIR))
    p.add_argument("--cache", default=None, help="also write resized copies to this folder")
    p.add_argument("--rebuild", action="store_true")
    args = p.parse_args()
    _, meta = load_apple_splits(args.data_dir, rebuild=args.rebuild)
    summarize_apple(meta)
    if args.cache:
        make_resized_cache(meta, args.data_dir, args.cache)


if __name__ == "__main__":
    main()
