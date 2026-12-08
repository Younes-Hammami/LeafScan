"""
crop_data.py — Tomate, vigne et poivron (PlantVillage) : splits groupés par feuille, figés.

Pourquoi grouper : PlantVillage photographie chaque feuille plusieurs fois (en moyenne ~4 photos,
jusqu'à ~17 pour le poivron sain), sous des angles différents. Un split image par image mettrait des
photos de la même feuille en train et en test : l'accuracy serait gonflée (fuite).

Groupes (union-find, un groupe va entièrement dans un seul split) :
  1. feuille officielle : config/plantvillage_leaf_map.json, extrait de leaf_grouping/leaf-map.json du
     dépôt officiel PlantVillage (identifiant de photo -> numéro de feuille, par dossier de classe) ;
  2. repli pour les images sans carte (vigne saine, mosaïque de la tomate, une partie du TYLCV) : les
     photos d'une même feuille ont des numéros consécutifs (vérifié sur 646 feuilles cartographiées sur
     709). On groupe par blocs de SEQ_BLOCK numéros, puis on EXCLUT toute image sans carte qui a, à moins
     de SEQ_GAP numéros, une image du même préfixe placée dans un autre split (feuille à cheval) ;
  3. copies : MD5 identique OU (pHash <= 2 ET dHash <= 4), mêmes seuils que l'olive.
Un groupe dont les étiquettes se contredisent est exclu.

Split : StratifiedGroupKFold (20 plis, seed 42) -> 3 plis test, 3 plis val, 14 plis train (15/15/70 %),
puis plafond par classe (tirage fixe) pour garder un temps d'entraînement raisonnable :
train <= 300, val <= 60, test <= 100 images par classe (réglable).

Les chemins sont relatifs à data/plantvillage/ et utilisent le nom de dossier d'origine
(champ « source_folder » de config/classes_<culture>.json), quel que soit le miroir Kaggle utilisé.

Usage :
  python src/crop_data.py --pv-root CHEMIN/plantvillage/color        # construit data/<culture>/splits.json
  python src/crop_data.py --pv-root ... --crops tomato --rebuild
"""

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from paths import CROP_CLASS_FILES, CROP_DATA_DIRS, PLANTVILLAGE_DIR, PLANTVILLAGE_LEAF_MAP, load_classes

PV_CROPS = ("tomato", "grape", "pepper")
IMG_EXTS = {".jpg", ".jpeg", ".png"}
PHASH_MAX, DHASH_MAX = 2, 4
N_FOLDS, TEST_FOLDS, VAL_FOLDS = 20, 3, 3
SEQ_BLOCK = 24       # taille des blocs de numéros de photo (repli sans carte)
SEQ_GAP = 4          # distance de numéro en dessous de laquelle deux photos peuvent être la même feuille
DEFAULT_CAPS = {"train": 300, "val": 60, "test": 100}
SKIP_DIR_PARTS = {"grayscale", "segmented"}
AUG_SUFFIX = re.compile(r"(_final_masked|_fliplr|_fliptb|_new30degfliplr|_180deg|_270deg|_90deg|\s+copy)$")
SEQ_RE = re.compile(r"^(.*?)[\s_]*(\d+)$")


# ---------------------------------------------
# NOMS
# ---------------------------------------------
def norm(name):
    """Nom de dossier normalisé : « Pepper,_bell___healthy » et « Pepper__bell___healthy » -> pepperbellhealthy."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def photo_id(filename):
    """Identifiant de photo d'origine : « 0a1b...___RS_HL 9159.JPG » -> « rs_hl 9159 »."""
    stem = Path(filename).stem
    base = stem.split("___", 1)[1] if "___" in stem else stem
    return AUG_SUFFIX.sub("", base.strip().lower()).strip()


def seq_key(pid):
    """(préfixe, numéro) de la photo, ou None : « rs_hl 9159 » -> ("rs_hl", 9159)."""
    m = SEQ_RE.match(pid)
    return (m.group(1), int(m.group(2))) if m else None


def crop_classes(crop):
    classes = load_classes(CROP_CLASS_FILES[crop])
    missing = [c["id"] for c in classes if not c.get("source_folder")]
    if missing:
        raise ValueError(f"{crop}: no 'source_folder' for {missing} in {CROP_CLASS_FILES[crop]}")
    return classes


def find_class_folders(root, classes):
    """{class_id: Path} : cherche sous root le dossier de chaque classe (nom normalisé), en évitant
    les variantes grayscale/segmented et en préférant un chemin qui contient « color »."""
    root = Path(root)
    wanted = {norm(c["source_folder"]): c["id"] for c in classes}
    found = defaultdict(list)
    for dirpath, dirnames, _ in os.walk(root, followlinks=True):
        dirnames.sort()
        rel_parts = {p.lower() for p in Path(dirpath).relative_to(root).parts}
        if rel_parts & SKIP_DIR_PARTS:
            dirnames[:] = []
            continue
        for d in dirnames:
            if norm(d) in wanted:
                found[wanted[norm(d)]].append(Path(dirpath) / d)
    out, missing = {}, []
    for c in classes:
        cands = sorted(found.get(c["id"], []), key=lambda p: ("color" not in [x.lower() for x in p.parts], str(p)))
        if not cands:
            missing.append(c["source_folder"])
            continue
        if len(cands) > 1:
            print(f"[INFO] {c['source_folder']}: {len(cands)} dossiers trouvés, utilisation de {cands[0]}")
        out[c["id"]] = cands[0]
    if missing:
        raise FileNotFoundError(f"Dossiers de classe introuvables sous {root} : {missing}")
    return out


def load_leaf_map(path=PLANTVILLAGE_LEAF_MAP):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["classes"]


# ---------------------------------------------
# HASHES
# ---------------------------------------------
_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _popcount64(a):
    return _POP[a.view(np.uint8).reshape(-1, 8)].sum(1)


def _pack(bits):
    return np.packbits(bits.astype(np.uint8)).view(">u8")[0].astype(np.uint64)


def image_hashes(paths, log_every=2000):
    import imagehash
    md5, ph, dh = [], np.zeros(len(paths), np.uint64), np.zeros(len(paths), np.uint64)
    for i, p in enumerate(paths):
        md5.append(hashlib.md5(p.read_bytes()).hexdigest())
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            ph[i] = _pack(imagehash.phash(rgb).hash.flatten())
            dh[i] = _pack(imagehash.dhash(rgb).hash.flatten())
        if log_every and (i + 1) % log_every == 0:
            print(f"  hashed {i + 1}/{len(paths)}", flush=True)
    return md5, ph, dh


def duplicate_pairs(md5, ph, dh):
    """Paires (i, j) d'images identiques (MD5) ou quasi identiques (pHash ET dHash proches)."""
    pairs = []
    by_md5 = defaultdict(list)
    for i, m in enumerate(md5):
        by_md5[m].append(i)
    for v in by_md5.values():
        pairs += [(v[0], j) for j in v[1:]]
    for i in range(len(ph) - 1):
        near = (_popcount64(ph[i + 1:] ^ ph[i]) <= PHASH_MAX) & (_popcount64(dh[i + 1:] ^ dh[i]) <= DHASH_MAX)
        pairs += [(i, int(j) + i + 1) for j in np.nonzero(near)[0]]
    return pairs


# ---------------------------------------------
# GROUPES + SPLIT
# ---------------------------------------------
class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, a):
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def assign_groups(records, leaf_map, dup_pairs=()):
    """
    records : [{rel, folder, label, pid}] -> ajoute « kind » (leaf | seq | file) et « group » (int).
    Images d'une même feuille officielle, d'un même bloc de numéros, ou copies -> même groupe.
    """
    uf = UnionFind(len(records))
    first = {}
    for i, r in enumerate(records):
        leaf = leaf_map.get(r["folder"], {}).get(r["pid"])
        sk = seq_key(r["pid"])
        if leaf is not None:
            r["kind"], key = "leaf", ("leaf", r["folder"], leaf)
        elif sk is not None:
            r["kind"], key = "seq", ("seq", r["folder"], sk[0], sk[1] // SEQ_BLOCK)
        else:
            r["kind"], key = "file", ("file", r["rel"])
        if key in first:
            uf.union(i, first[key])
        else:
            first[key] = i
    for i, j in dup_pairs:
        uf.union(i, j)
    for i, r in enumerate(records):
        r["group"] = uf.find(i)
    return records


def boundary_exclusions(records, which):
    """
    Indices des images sans carte (kind == seq) dont une voisine (même dossier, même préfixe, numéro
    à <= SEQ_GAP) est dans un autre split : elles pourraient appartenir à une feuille à cheval.
    """
    seqs = defaultdict(list)
    for i, r in enumerate(records):
        sk = seq_key(r["pid"])
        if sk is not None:
            seqs[(r["folder"], sk[0])].append((sk[1], i))
    out = set()
    for v in seqs.values():
        v.sort()
        nums = np.array([n for n, _ in v])
        for a, (n, i) in enumerate(v):
            if records[i]["kind"] != "seq":
                continue
            lo, hi = np.searchsorted(nums, n - SEQ_GAP), np.searchsorted(nums, n + SEQ_GAP, side="right")
            if any(which[v[b][1]] != which[i] for b in range(lo, hi)):
                out.add(i)
    return out


def split_groups(labels, groups, seed):
    """StratifiedGroupKFold : 3 plis test, 3 plis val, le reste train. Retourne un tableau de noms de split."""
    fold = np.empty(len(labels), dtype=int)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for f, (_, te) in enumerate(sgkf.split(np.zeros(len(labels)), labels, groups)):
        fold[te] = f
    return np.where(fold < TEST_FOLDS, "test", np.where(fold < TEST_FOLDS + VAL_FOLDS, "val", "train"))


def build_crop_splits(crop, pv_root, seed=42, caps=None, leaf_map=None, use_hashes=True):
    caps = {**DEFAULT_CAPS, **(caps or {})}
    classes = crop_classes(crop)
    class_ids = [c["id"] for c in classes]
    folders = find_class_folders(pv_root, classes)
    leaf_map = leaf_map if leaf_map is not None else load_leaf_map()

    records = []
    for label, c in enumerate(classes):
        for p in sorted(folders[c["id"]].iterdir()):
            if p.suffix.lower() in IMG_EXTS and p.is_file():
                records.append({"rel": f"{c['source_folder']}/{p.name}", "path": p, "folder": c["source_folder"],
                                "label": label, "pid": photo_id(p.name)})
    print(f"[{crop}] {len(records)} images dans {len(classes)} classes")

    pairs = []
    if use_hashes:
        print(f"[{crop}] hashes MD5 / pHash / dHash (une fois)...", flush=True)
        md5, ph, dh = image_hashes([r["path"] for r in records])
        pairs = duplicate_pairs(md5, ph, dh)
    assign_groups(records, leaf_map, pairs)

    members = defaultdict(list)
    for i, r in enumerate(records):
        members[r["group"]].append(i)
    conflicting = {g for g, v in members.items() if len({records[i]["label"] for i in v}) > 1}
    excluded = [{"path": records[i]["rel"], "reason": "conflicting_labels_in_group"}
                for g in sorted(conflicting) for i in members[g]]
    keep = [i for i, r in enumerate(records) if r["group"] not in conflicting]

    y = np.array([records[i]["label"] for i in keep])
    g = np.array([records[i]["group"] for i in keep])
    which_keep = split_groups(y, g, seed)
    which = {i: w for i, w in zip(keep, which_keep)}
    for k in ("train", "val", "test"):        # aucun groupe partagé entre deux splits
        inside = {int(g[j]) for j in np.nonzero(which_keep == k)[0]}
        outside = {int(g[j]) for j in np.nonzero(which_keep != k)[0]}
        assert not (inside & outside), f"group leak in {k}"

    boundary = boundary_exclusions([records[i] for i in keep], which_keep)
    boundary = {keep[j] for j in boundary}
    excluded += [{"path": records[i]["rel"], "reason": "sequence_boundary"} for i in sorted(boundary)]

    available = {k: Counter() for k in ("train", "val", "test")}
    pools = {k: defaultdict(list) for k in ("train", "val", "test")}
    for i in keep:
        if i in boundary:
            continue
        r = records[i]
        pools[which[i]][r["label"]].append(r["rel"])
        available[which[i]][r["label"]] += 1
    rng = random.Random(seed)
    out = {}
    for k in ("train", "val", "test"):
        out[k] = []
        for label in range(len(classes)):
            rels = sorted(pools[k][label])
            if len(rels) > caps[k]:
                rels = sorted(rng.sample(rels, caps[k]))
            out[k] += [[rel, label] for rel in rels]

    kinds = Counter(records[i]["kind"] for i in keep)
    n_leaves = len({records[i]["group"] for i in keep})
    return {
        "dataset": "PlantVillage (raw/color), spMohanty/PlantVillage-Dataset",
        "crop": crop,
        "class_ids": class_ids,
        "source_folders": [c["source_folder"] for c in classes],
        "seed": seed,
        "caps_per_class": caps,
        "split_rule": f"StratifiedGroupKFold(n_splits={N_FOLDS}, shuffle=True): {TEST_FOLDS} folds test, "
                      f"{VAL_FOLDS} folds val, rest train; then at most caps_per_class images per class and split "
                      f"(seeded random sample)",
        "group_rule": "same official PlantVillage leaf (config/plantvillage_leaf_map.json); otherwise same block of "
                      f"{SEQ_BLOCK} consecutive photo numbers, and unmapped images within {SEQ_GAP} numbers of an "
                      "image in another split are excluded; plus md5 identical OR "
                      f"(phash<={PHASH_MAX} AND dhash<={DHASH_MAX})" if use_hashes else "(hashes skipped)",
        "stats": {"images": len(records), "kept": len(keep) - len(boundary), "groups": n_leaves,
                  "images_by_grouping": dict(kinds), "duplicate_pairs": len(pairs),
                  "excluded_conflicting": sum(e["reason"] == "conflicting_labels_in_group" for e in excluded),
                  "excluded_boundary": len(boundary),
                  "available_before_cap": {k: [available[k][i] for i in range(len(classes))] for k in available}},
        **out,
        "excluded": excluded,
    }


# ---------------------------------------------
# CHARGEMENT
# ---------------------------------------------
def splits_path(crop, data_dir=None):
    return Path(data_dir or CROP_DATA_DIRS[crop]) / "splits.json"


def load_crop_splits(crop, data_dir=None, image_root=None, pv_root=None, seed=42, rebuild=False):
    """
    Charge data/<crop>/splits.json (le construit depuis pv_root s'il manque).
    image_root : dossier contenant les dossiers de classe d'origine (défaut data/plantvillage).
    Retourne ({train, val, test: [(Path, label)]}, meta).
    """
    path = splits_path(crop, data_dir)
    class_ids = [c["id"] for c in crop_classes(crop)]
    meta = None
    if path.exists() and not rebuild:
        meta = json.loads(path.read_text(encoding="utf-8"))
        if (meta["class_ids"], meta["seed"]) != (class_ids, seed):
            print(f"[INFO] {path} construit avec d'autres paramètres : reconstruction.")
            meta = None
    if meta is None:
        meta = build_crop_splits(crop, pv_root or image_root or PLANTVILLAGE_DIR, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"[OK] {crop} splits -> {path}")
    root = Path(image_root or PLANTVILLAGE_DIR)
    return {k: [(root / rel, lbl) for rel, lbl in meta[k]] for k in ("train", "val", "test")}, meta


def missing_images(meta, root):
    root = Path(root)
    return [rel for k in ("train", "val", "test") for rel, _ in meta[k] if not (root / rel).is_file()]


def summarize(meta):
    ids = meta["class_ids"]
    for k in ("train", "val", "test"):
        c = Counter(lbl for _, lbl in meta[k])
        print(f"  {k:<5} {len(meta[k]):>5}  (" + ", ".join(f"{cid}={c[i]}" for i, cid in enumerate(ids)) + ")")
    s = meta["stats"]
    print(f"  {s['images']} images, {s['groups']} groupes (feuilles), {s['duplicate_pairs']} paires de copies, "
          f"exclues : {s['excluded_conflicting']} (étiquettes contradictoires) + {s['excluded_boundary']} "
          f"(feuille à cheval possible) | regroupement : {s['images_by_grouping']}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Build / check the PlantVillage crop splits")
    p.add_argument("--crops", nargs="+", choices=PV_CROPS, default=list(PV_CROPS))
    p.add_argument("--pv-root", default=str(PLANTVILLAGE_DIR),
                   help="folder containing the PlantVillage class folders (e.g. .../plantvillage dataset/color)")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--check", action="store_true", help="also check that every split image exists under --pv-root")
    args = p.parse_args()
    for crop in args.crops:
        print(f"=== {crop} ===")
        _, meta = load_crop_splits(crop, pv_root=args.pv_root, rebuild=args.rebuild)
        summarize(meta)
        if args.check:
            folders = find_class_folders(args.pv_root, crop_classes(crop))
            miss = [rel for rel in (r for k in ("train", "val", "test") for r, _ in meta[k])
                    if not (folders[meta["class_ids"][meta["source_folders"].index(rel.split("/")[0])]]
                            / rel.split("/", 1)[1]).is_file()]
            print(f"  images manquantes : {len(miss)}" + (f", ex. {miss[:3]}" if miss else ""))


if __name__ == "__main__":
    main()
