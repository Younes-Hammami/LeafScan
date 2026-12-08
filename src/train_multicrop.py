"""
train_multicrop.py — Étape 3 : cinq cultures apprises l'une après l'autre dans le même modèle.

    olive (modèle de départ) -> pomme -> tomate -> vigne -> poivron

Chaque méthode suit sa PROPRE chaîne depuis le modèle olive (models/best_efficientnet_b0.pth) : à chaque
étape on ajoute une tête (MultiHeadNet.add_head), on entraîne, on choisit le checkpoint, puis l'étape
suivante repart de ce checkpoint. Ainsi « naive » reste du fine-tuning naïf du début à la fin, et
l'importance utilisée par la métaplasticité et EWC est calculée sur les modèles de leur propre chaîne.

Méthodes (--methods) :
  naive   fine-tuning ordinaire du backbone (m = 0)
  meta    adaptation guidée par la Fisher, inspirée de la métaplasticité (part protégée --protect-frac)
  ewc     Elastic Weight Consolidation (λ = --ewc-lambda-mult × nombre d'images de chaque Fisher)
  frozen  backbone figé : seules les nouvelles têtes apprennent (aucun oubli possible)

Importance cumulée : après chaque étape, Fisher empirique par échantillon de la culture qui vient d'être
apprise (sa tête, son train, au plus --fisher-max-images images), ajoutée à l'importance des cultures
précédentes (--fisher-accumulate sum | max). m est recalibré à chaque étape sur l'importance cumulée
(même règle qu'à l'étape 2 : la part --protect-frac des poids reçoit au plus la moitié de sa mise à jour).
EWC utilise la même importance cumulée, ancrée sur les poids de fin d'étape précédente.

Contrainte de rétention : à chaque epoch, TOUTES les cultures déjà apprises doivent rester à
--retention-tol points au plus de leur accuracy de validation de référence (mesurée juste après leur
apprentissage ; pour l'olive, le modèle d'origine). Choix du checkpoint (validation uniquement) :
meilleur macro-F1 de la nouvelle culture parmi les epochs qui respectent la contrainte ; si aucune ne la
respecte, c'est signalé et la chaîne continue avec le meilleur non contraint.

Sorties : results/multicrop/run_<méthode>.json, figures, results/results_multicrop.json et
models/multicrop/<méthode>__final.pth (modèle 5 têtes, directement utilisable par l'application).

Usage :
  python src/train_multicrop.py --benchmark                 # estime la durée totale puis s'arrête
  python src/train_multicrop.py                             # naive, meta 5 %, frozen, EWC ×1
  python src/train_multicrop.py --methods naive meta --max-per-split 24 --img-size 96 --epochs 2 --freeze-epochs 1
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from apple_data import load_apple_splits, make_resized_cache
from crop_data import PV_CROPS, load_crop_splits, missing_images
from data import LeafDataset, build_transforms, load_splits
from metaplasticity import EWCPenalty, MetaplasticUpdate, accumulate_importance, calibrate_m, compute_fisher
from multihead import from_olive_checkpoint, save_multihead
from paths import (APPLE_DIR, CROP_CLASS_FILES, DATA_DIR, MODELS_DIR, MULTICROP_MODELS_DIR, MULTICROP_RESULTS_DIR,
                   PLANTVILLAGE_DIR, load_classes)
from train_continual import class_weights, evaluate, make_optimizer, seed_everything, subsample

METHODS = ("naive", "meta", "ewc", "frozen")
DEFAULT_SEQUENCE = ("apple", "tomato", "grape", "pepper")
CROP_FR = {"olive": "olivier", "apple": "pommier", "tomato": "tomate", "grape": "vigne", "pepper": "poivron"}
METHOD_LABEL = {"naive": "naive (m=0)", "meta": "méta (top {pf:.0%})", "ewc": "EWC (λ={mult:g}×N)",
                "frozen": "backbone figé"}
METHOD_COLOR = {"naive": "#2563eb", "meta": "#16a34a", "ewc": "#ea580c", "frozen": "#6b7280"}
METHOD_STYLE = {"naive": dict(marker="o", ls="-"), "meta": dict(marker="s", ls="-"),
                "ewc": dict(marker="^", ls="--"), "frozen": dict(marker="x", ls="-")}   # lisible même si deux courbes se superposent


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Continual learning over 5 crops (olive first)")
    p.add_argument("--crops", nargs="+", choices=("apple",) + PV_CROPS, default=list(DEFAULT_SEQUENCE),
                   help="crops learned after olive, in this order")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=["naive", "meta", "frozen", "ewc"])
    p.add_argument("--protect-frac", type=float, default=0.05)
    p.add_argument("--ewc-lambda-mult", type=float, default=1.0)
    p.add_argument("--fisher-accumulate", choices=("sum", "max"), default="sum")
    p.add_argument("--fisher-max-images", type=int, default=1000, help="per crop, seeded subsample of its train")
    p.add_argument("--epochs", type=int, default=8, help="epochs per stage (fixed, no early stopping)")
    p.add_argument("--freeze-epochs", type=int, default=2, help="head-only warm-up epochs at each stage")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--retention-tol", type=float, default=2.0, help="max val accuracy drop for every previous crop")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--olive-checkpoint", default=str(MODELS_DIR / "best_efficientnet_b0.pth"))
    p.add_argument("--olive-dir", default=str(DATA_DIR))
    p.add_argument("--apple-dir", default=str(APPLE_DIR))
    p.add_argument("--apple-cache", default=None, help="folder for resized apple images (created if needed)")
    p.add_argument("--pv-root", default=str(PLANTVILLAGE_DIR), help="folder holding the PlantVillage class folders")
    p.add_argument("--img-size", type=int, default=None, help="default: the olive checkpoint's (224)")
    p.add_argument("--max-per-split", type=int, default=None, help="smoke tests only: subsample every split")
    p.add_argument("--benchmark", action="store_true", help="time Fisher + epochs, print the projected total, exit")
    p.add_argument("--out-models", default=str(MULTICROP_MODELS_DIR))
    p.add_argument("--out-results", default=str(MULTICROP_RESULTS_DIR))
    a = p.parse_args(argv)
    if not 0 <= a.freeze_epochs < a.epochs:
        p.error("need 0 <= --freeze-epochs < --epochs")
    if len(set(a.crops)) != len(a.crops):
        p.error("--crops must not repeat a crop")
    return a


def method_label(r):
    return METHOD_LABEL[r["method"]].format(pf=r.get("protect_frac", 0), mult=r.get("lambda_mult", 0))


# ---------------------------------------------
# DONNÉES
# ---------------------------------------------
def load_all_crops(a, img_size, device):
    """{crop: {ids, splits, weights, loaders...}} pour l'olive et chaque culture de --crops."""
    train_tf, eval_tf = build_transforms(img_size, True), build_transforms(img_size, False)
    pin = device.type == "cuda"

    def loader(items, tf, shuffle, persistent):
        g = torch.Generator().manual_seed(a.seed)      # même ordre et mêmes augmentations pour chaque méthode
        return DataLoader(LeafDataset(items, tf), batch_size=a.batch_size, shuffle=shuffle, generator=g,
                          num_workers=a.num_workers, pin_memory=pin,
                          persistent_workers=persistent and a.num_workers > 0)

    crops = {}
    for crop in ("olive", *a.crops):
        ids = [c["id"] for c in load_classes(CROP_CLASS_FILES[crop])]
        if crop == "olive":
            splits, _ = load_splits(a.olive_dir, ids)
        elif crop == "apple":
            splits, meta = load_apple_splits(a.apple_dir)
            if a.apple_cache:
                make_resized_cache(meta, a.apple_dir, a.apple_cache)
                splits, _ = load_apple_splits(a.apple_dir, image_root=a.apple_cache)
        else:
            splits, meta = load_crop_splits(crop, image_root=a.pv_root)
            miss = missing_images(meta, a.pv_root)
            if miss:
                sys.exit(f"{crop}: {len(miss)} image(s) des splits introuvables sous {a.pv_root}, ex. {miss[:3]}")
        if a.max_per_split:
            splits = {k: subsample(v, a.max_per_split, a.seed) for k, v in splits.items()}
        fisher_items = subsample(splits["train"], a.fisher_max_images, a.seed)
        crops[crop] = {
            "ids": ids, "sizes": {k: len(v) for k, v in splits.items()},
            "weights": class_weights(splits["train"], len(ids)),
            "make_train_loader": (lambda items=splits["train"]: loader(items, train_tf, True, False)),
            "val_loader": loader(splits["val"], eval_tf, False, True),
            "test_loader": loader(splits["test"], eval_tf, False, False),
            "fisher_ds": LeafDataset(fisher_items, eval_tf),
        }
        print(f"  {crop:<7} classes {len(ids):>2} | train {len(splits['train']):>5} val {len(splits['val']):>4} "
              f"test {len(splits['test']):>4} | Fisher sur {len(fisher_items)} images", flush=True)
    if a.max_per_split:
        print(f"[SMOKE] every split subsampled to <= {a.max_per_split} images")
    return crops


# ---------------------------------------------
# UNE ÉTAPE
# ---------------------------------------------
def train_stage(model, method, crop, learned, ref_val, importance, n_fisher, ctx):
    """Apprend `crop`, garde l'œil sur toutes les cultures de `learned`. Retourne le résumé de l'étape."""
    a, device, crops = ctx["args"], ctx["device"], ctx["crops"]
    info = crops[crop]
    shared = model.shared_named_parameters()
    criterion = nn.CrossEntropyLoss(weight=info["weights"].to(device))

    update = ewc = None
    stage = {"crop": crop}
    if method == "meta":
        calib = calibrate_m(importance, [a.protect_frac])[0]
        update = MetaplasticUpdate(shared, importance, calib["m"])
        stage["m_calibration"] = calib
    elif method == "ewc":
        lam = a.ewc_lambda_mult * n_fisher
        ewc = EWCPenalty(shared, importance, lam)      # ancre = poids de fin d'étape précédente
        stage["lambda"] = lam

    floors = {c: ref_val[c]["accuracy"] - a.retention_tol for c in learned}
    hist = {"epoch": [], "phase": [], "train_loss": [], "new_val_loss": [], "new_val_acc": [], "new_val_macro_f1": [],
            "val_acc": {c: [] for c in learned}, "retention_ok": [], "lr": [], "epoch_time_s": []}
    best = {"constrained": None, "unconstrained": None}
    phase = None
    loader = info["make_train_loader"]()
    t_start = time.time()
    for epoch in range(1, a.epochs + 1):
        new_phase = "head" if (epoch <= a.freeze_epochs or method == "frozen") else "full"
        if new_phase != phase:
            phase = new_phase
            model.set_backbone_trainable(phase == "full")
            model.set_heads_trainable({crop})
            opt, sched = make_optimizer(model, a.head_lr if phase == "head" else a.lr, a.weight_decay)
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x, crop), y)
            tot += loss.item() * x.size(0)
            n += x.size(0)
            if ewc is not None and phase == "full":
                loss = loss + ewc()
            loss.backward()
            if update is not None and phase == "full":
                update.step(opt)
            else:
                opt.step()
        nv = evaluate(model, crop, info["val_loader"], device, info["ids"])
        olds = {c: evaluate(model, c, crops[c]["val_loader"], device, crops[c]["ids"]) for c in learned}
        ok = all(olds[c]["accuracy"] >= floors[c] for c in learned)
        lr = opt.param_groups[0]["lr"]
        sched.step(nv["loss"])
        for k, v in (("epoch", epoch), ("phase", phase), ("train_loss", round(tot / n, 4)),
                     ("new_val_loss", nv["loss"]), ("new_val_acc", nv["accuracy"]),
                     ("new_val_macro_f1", nv["macro_f1"]), ("retention_ok", ok), ("lr", lr),
                     ("epoch_time_s", round(time.time() - t0, 1))):
            hist[k].append(v)
        for c in learned:
            hist["val_acc"][c].append(olds[c]["accuracy"])

        marks = []
        for key, allowed in (("unconstrained", True), ("constrained", ok)):
            if allowed and (best[key] is None or nv["macro_f1"] > best[key]["new_val_macro_f1"]):
                best[key] = {"epoch": epoch, "new_val_macro_f1": nv["macro_f1"], "new_val_acc": nv["accuracy"],
                             "old_val_acc": {c: olds[c]["accuracy"] for c in learned},
                             "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
                marks.append("C" if key == "constrained" else "U")
        olds_txt = " ".join(f"{c[:5]} {olds[c]['accuracy']:5.1f}{'' if olds[c]['accuracy'] >= floors[c] else '!'}"
                            for c in learned)
        print(f"  [{method}|{crop}] ep {epoch:>2} {phase:<4} loss {tot / n:.4f} | {crop} val F1 {nv['macro_f1']:6.2f} "
              f"| {olds_txt} | {time.time() - t0:4.0f}s {'best:' + '+'.join(marks) if marks else ''}", flush=True)

    key = "constrained" if best["constrained"] is not None else "unconstrained"
    if key == "unconstrained":
        print(f"  [{method}|{crop}] AUCUNE epoch ne garde toutes les cultures à {a.retention_tol:g} points de leur "
              f"référence : la chaîne continue avec le meilleur checkpoint NON contraint.")
    chosen = best[key]
    model.load_state_dict(chosen.pop("state_dict"))
    best["unconstrained"].pop("state_dict", None)
    if best["constrained"] is not None:
        best["constrained"].pop("state_dict", None)
    stage.update({
        "history": hist, "train_time_s": round(time.time() - t_start, 1), "selection": key,
        "constraint_met": key == "constrained", "chosen": chosen,
        "best_unconstrained_epoch": best["unconstrained"]["epoch"],
        "floors_val_acc": {c: round(f, 2) for c, f in floors.items()},
        "min_val_acc_during_stage": {c: min(hist["val_acc"][c]) for c in learned},
    })
    if update is not None:
        stage["plasticity"] = update.summary()
    return stage


# ---------------------------------------------
# UNE CHAÎNE (une méthode, toutes les étapes)
# ---------------------------------------------
def run_chain(method, ctx):
    a, device, crops = ctx["args"], ctx["device"], ctx["crops"]
    name = {"meta": f"meta_top{a.protect_frac * 100:g}pct", "ewc": f"ewc_x{a.ewc_lambda_mult:g}"}.get(method, method)
    print(f"\n=== chaîne {name} : olive -> {' -> '.join(a.crops)} ===", flush=True)
    model, _ = from_olive_checkpoint(a.olive_checkpoint)
    model.freeze_batchnorm()
    model.to(device)
    learned = ["olive"]
    ref_val = {"olive": ctx["olive_ref_val"]}
    just_learned_test = {"olive": ctx["olive_ref_test"]["accuracy"]}
    fishers = {"olive": ctx["olive_fisher"]}
    rows_test = [{"after": "olive", "acc": {"olive": ctx["olive_ref_test"]["accuracy"]},
                  "macro_f1": {"olive": ctx["olive_ref_test"]["macro_f1"]}}]
    rows_val = [{"after": "olive", "acc": {"olive": ctx["olive_ref_val"]["accuracy"]}}]
    stages, fisher_times = [], {}
    t_chain = time.time()
    for s, crop in enumerate(a.crops, 1):
        seed_everything(a.seed)                       # même tête initiale pour toutes les méthodes
        model.add_head(crop, len(crops[crop]["ids"]))
        importance = None
        if method in ("meta", "ewc"):
            importance = accumulate_importance([fishers[c] for c in learned], a.fisher_accumulate)
            importance = {k: v.to(device) for k, v in importance.items()}
        stage = train_stage(model, method, crop, learned, ref_val, importance, ctx["n_fisher"], ctx)
        del importance

        now = learned + [crop]
        test = {c: evaluate(model, c, crops[c]["test_loader"], device, crops[c]["ids"]) for c in now}
        ref_val[crop] = evaluate(model, crop, crops[crop]["val_loader"], device, crops[crop]["ids"])
        just_learned_test[crop] = test[crop]["accuracy"]
        rows_test.append({"after": crop, "acc": {c: test[c]["accuracy"] for c in now},
                          "macro_f1": {c: test[c]["macro_f1"] for c in now}})
        rows_val.append({"after": crop, "acc": {**stage["chosen"]["old_val_acc"], crop: ref_val[crop]["accuracy"]}})
        stage["test"] = test
        stage["test_forgetting"] = {c: round(just_learned_test[c] - test[c]["accuracy"], 2) + 0.0 for c in learned}
        print(f"  [{name}] après {crop} ({stage['selection']}, epoch {stage['chosen']['epoch']}) TEST : "
              + " | ".join(f"{c} {test[c]['accuracy']:.1f}" for c in now), flush=True)

        if method in ("meta", "ewc") and s < len(a.crops):
            t0 = time.time()
            fishers[crop], _ = compute_fisher(model, crop, crops[crop]["fisher_ds"], model.shared_named_parameters(),
                                              device, kind="empirical", seed=a.seed, num_workers=a.num_workers,
                                              log_every=0)
            fishers[crop] = {k: v.cpu() for k, v in fishers[crop].items()}
            fisher_times[crop] = round(time.time() - t0, 1)
            print(f"  [{name}] Fisher {crop} : {fisher_times[crop]:.0f}s", flush=True)
        stages.append(stage)
        learned = now

    final = rows_test[-1]["acc"]
    forgetting = {c: round(just_learned_test[c] - final[c], 2) + 0.0 for c in learned[:-1]}
    ckpt = ctx["out_models"] / f"{name}__final.pth"
    save_multihead(ckpt, model, ctx["img_size"], {c: crops[c]["ids"] for c in learned},
                   extra={"method": method, "sequence": learned})
    out = {"name": name, "method": method, "sequence": learned,
           **({"protect_frac": a.protect_frac} if method == "meta" else {}),
           **({"lambda_mult": a.ewc_lambda_mult} if method == "ewc" else {}),
           "stages": stages, "acc_matrix_test": rows_test, "acc_matrix_val": rows_val,
           "just_learned_test_acc": just_learned_test, "final_test_acc": final,
           "test_forgetting_final": forgetting,
           "avg_final_test_acc": round(float(np.mean(list(final.values()))), 2),
           "avg_forgetting": round(float(np.mean(list(forgetting.values()))), 2) if forgetting else 0.0,
           "max_forgetting": max(forgetting.values()) if forgetting else 0.0,
           "all_constraints_met": all(st["constraint_met"] for st in stages),
           "fisher_time_s": fisher_times, "chain_time_s": round(time.time() - t_chain, 1),
           "checkpoint": ckpt.name}
    (ctx["out_results"] / f"run_{name}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float),
                                                         encoding="utf-8")
    return out


# ---------------------------------------------
# FIGURES
# ---------------------------------------------
def plot_retention(runs, ctx, path):
    """Une case par culture déjà apprise : son accuracy de validation au fil de toutes les epochs suivantes."""
    crops_seq = runs[0]["sequence"]
    watched = crops_seq[:-1]
    ncol = min(2, len(watched))
    nrow = int(np.ceil(len(watched) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.5 * ncol, 4.2 * nrow), squeeze=False)
    E = ctx["args"].epochs
    for ax, c in zip(axes.flat, watched):
        start = crops_seq.index(c)               # c est surveillée pendant les étapes start+1, ...
        for r in runs:
            xs, ys = [], []
            for st_i, st in enumerate(r["stages"]):
                if st_i + 1 <= start:
                    continue
                xs += [st_i * E + e for e in st["history"]["epoch"]]
                ys += st["history"]["val_acc"][c]
            ax.plot(xs, ys, ms=3.5, lw=1.4, color=METHOD_COLOR[r["method"]], label=method_label(r),
                    **METHOD_STYLE[r["method"]])
        refs = {r["method"]: (r["acc_matrix_val"][start]["acc"][c]) for r in runs}
        for m, v in refs.items():
            ax.axhline(v - ctx["args"].retention_tol, color=METHOD_COLOR[m], lw=0.8, ls=":")
        for st_i in range(start, len(crops_seq) - 1):
            ax.axvline(st_i * E + 0.5, color="black", lw=0.6, alpha=0.4)
            ax.text(st_i * E + 0.8, 1.0, f"+{CROP_FR[crops_seq[st_i + 1]]}", transform=ax.get_xaxis_transform(),
                    fontsize=8, va="top")
        ax.set_title(f"{CROP_FR[c].capitalize()} : accuracy de validation", fontweight="bold")
        ax.set_xlabel("Epoch (toutes étapes confondues)")
        ax.set_ylabel("Accuracy (%)")
        ax.grid(alpha=0.3)
    for ax in list(axes.flat)[len(watched):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=8, loc="lower left")
    fig.suptitle(f"Oubli au fil des étapes (pointillés : seuil de rétention, -{ctx['args'].retention_tol:g} pts)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_matrices(runs, path):
    seq = runs[0]["sequence"]
    fig, axes = plt.subplots(1, len(runs), figsize=(4.6 * len(runs), 4.4), squeeze=False)
    for ax, r in zip(axes[0], runs):
        mat = np.full((len(seq), len(seq)), np.nan)
        for i, row in enumerate(r["acc_matrix_test"]):
            for j, c in enumerate(seq):
                if c in row["acc"]:
                    mat[i, j] = row["acc"][c]
        ax.imshow(mat, cmap="Greens", vmin=50, vmax=100)
        for i in range(len(seq)):
            for j in range(len(seq)):
                if not np.isnan(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=8,
                            color="white" if mat[i, j] > 85 else "black")
        ax.set_xticks(range(len(seq)), [CROP_FR[c] for c in seq], rotation=30, fontsize=8)
        ax.set_yticks(range(len(seq)), [f"après {CROP_FR[c]}" for c in seq], fontsize=8)
        ax.set_title(f"{method_label(r)}\nacc. moyenne finale {r['avg_final_test_acc']:.1f} %", fontsize=10,
                     fontweight="bold")
    fig.suptitle("Matrice d'accuracy (test) : ligne = étape, colonne = culture", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_forgetting(runs, path):
    olds = runs[0]["sequence"][:-1]
    w = 0.8 / len(runs)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, r in enumerate(runs):
        vals = [r["test_forgetting_final"][c] for c in olds]
        ax.bar(np.arange(len(olds)) + (i - (len(runs) - 1) / 2) * w, vals, w, color=METHOD_COLOR[r["method"]],
               label=f"{method_label(r)} (moy. {r['avg_forgetting']:+.1f})")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(olds)), [CROP_FR[c] for c in olds])
    ax.set_ylabel("Oubli (points d'accuracy test)\njuste après apprentissage − fin")
    ax.set_title(f"Oubli de chaque culture à la fin des {len(runs[0]['sequence'])} étapes (test)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------
# BENCHMARK
# ---------------------------------------------
def benchmark(ctx, fisher_time):
    """Mesure une epoch complète sur la culture la plus grosse, puis extrapole à toutes les étapes."""
    a, device, crops = ctx["args"], ctx["device"], ctx["crops"]
    big = max(a.crops, key=lambda c: crops[c]["sizes"]["train"])
    model, _ = from_olive_checkpoint(a.olive_checkpoint)
    model.freeze_batchnorm()
    model.to(device)
    model.add_head(big, len(crops[big]["ids"]))
    model.set_backbone_trainable(True)
    model.set_heads_trainable({big})
    shared = model.shared_named_parameters()
    update = MetaplasticUpdate(shared, {n: torch.rand_like(p) for n, p in shared}, 1.0)
    opt, _ = make_optimizer(model, a.lr, a.weight_decay)
    crit = nn.CrossEntropyLoss()

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    sync()
    t0 = time.time()
    model.train()
    for x, y in crops[big]["make_train_loader"]():
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        crit(model(x, big), y).backward()
        update.step(opt)
    sync()
    t_train = (time.time() - t0) / crops[big]["sizes"]["train"]
    t0 = time.time()
    evaluate(model, big, crops[big]["val_loader"], device, crops[big]["ids"])
    sync()
    t_eval = (time.time() - t0) / crops[big]["sizes"]["val"]
    t_fisher = fisher_time / ctx["n_fisher"]

    per_chain, learned = 0.0, ["olive"]
    for s, c in enumerate(a.crops, 1):
        evals = sum(crops[x]["sizes"]["val"] for x in learned + [c])
        tests = sum(crops[x]["sizes"]["test"] for x in learned + [c])
        per_chain += a.epochs * (crops[c]["sizes"]["train"] * t_train + evals * t_eval) + tests * t_eval
        learned.append(c)
    fisher_per_chain = sum(len(crops[c]["fisher_ds"]) for c in a.crops[:-1]) * t_fisher
    total = 0.0
    for m in a.methods:
        total += per_chain * (0.6 if m == "frozen" else 1.0) + (fisher_per_chain if m in ("meta", "ewc") else 0)
    total = (total + fisher_time) * 1.15
    print(f"\nBENCHMARK : {t_train * 1000:.1f} ms/image d'entraînement, {t_eval * 1000:.1f} ms/image d'évaluation, "
          f"Fisher {t_fisher * 1000:.0f} ms/image")
    print(f"  une chaîne ({len(a.crops)} étapes x {a.epochs} epochs) ≈ {per_chain / 60:.1f} min "
          f"(+ {fisher_per_chain / 60:.1f} min de Fisher pour meta/EWC)")
    print(f"  {len(a.methods)} méthodes {a.methods} : durée totale estimée ≈ {total / 60:.0f} min (+15 % de marge)")


# ---------------------------------------------
# MAIN
# ---------------------------------------------
def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    a = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else None
    out_models, out_results = Path(a.out_models), Path(a.out_results)
    out_models.mkdir(parents=True, exist_ok=True)
    out_results.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}{f' ({gpu})' if gpu else ''} | methods: {a.methods} | olive -> {' -> '.join(a.crops)}")

    olive_model, olive_meta = from_olive_checkpoint(a.olive_checkpoint, device)
    olive_ids = [c["id"] for c in load_classes(CROP_CLASS_FILES["olive"])]
    if olive_meta["class_ids"] != olive_ids:
        sys.exit(f"Olive checkpoint classes {olive_meta['class_ids']} != config/classes.json {olive_ids}")
    img_size = a.img_size or olive_meta["img_size"]
    crops = load_all_crops(a, img_size, device)
    ctx = {"args": a, "device": device, "img_size": img_size, "crops": crops,
           "out_models": out_models, "out_results": out_results}

    ctx["olive_ref_val"] = evaluate(olive_model, "olive", crops["olive"]["val_loader"], device, olive_ids)
    ctx["olive_ref_test"] = evaluate(olive_model, "olive", crops["olive"]["test_loader"], device, olive_ids)
    print(f"Olive (modèle d'origine) : val acc {ctx['olive_ref_val']['accuracy']:.2f} | "
          f"test acc {ctx['olive_ref_test']['accuracy']:.2f}")

    olive_model.freeze_batchnorm()
    t0 = time.time()
    fisher, n = compute_fisher(olive_model, "olive", crops["olive"]["fisher_ds"],
                               olive_model.shared_named_parameters(), device, kind="empirical", seed=a.seed,
                               num_workers=a.num_workers, log_every=0)
    fisher_time = time.time() - t0
    ctx["olive_fisher"] = {k: v.cpu() for k, v in fisher.items()}
    ctx["n_fisher"] = n
    print(f"Fisher olive (empirique, par échantillon) sur {n} images : {fisher_time:.0f}s")
    del olive_model, fisher

    if a.benchmark:
        benchmark(ctx, fisher_time)
        return

    runs, t_all = [], time.time()
    for method in a.methods:
        runs.append(run_chain(method, ctx))
    total = time.time() - t_all

    plot_retention(runs, ctx, out_results / "multicrop_retention.png")
    plot_matrices(runs, out_results / "multicrop_acc_matrix.png")
    plot_forgetting(runs, out_results / "multicrop_forgetting.png")

    summary = {
        "method_note": "Each method runs its own chain olive -> " + " -> ".join(a.crops) + ". Importance = sum (or max) "
                       "of per-sample empirical Fisher diagonals of every crop learned so far, each computed on the "
                       "chain's own model right after that crop; m recalibrated at each stage so that protect_frac "
                       "of the shared weights get f < 0.5. EWC uses the same accumulated Fisher, anchored at the end "
                       "of the previous stage. BatchNorm fully frozen.",
        "config": {k: (str(v) if k.endswith(("checkpoint", "dir", "cache", "root")) or k.startswith("out_") else v)
                   for k, v in vars(a).items()} | {"img_size": img_size, "device": device.type, "gpu_name": gpu},
        "data": {c: crops[c]["sizes"] for c in crops},
        "olive_reference": {"val": ctx["olive_ref_val"], "test": ctx["olive_ref_test"]},
        "olive_fisher": {"num_images": n, "time_s": round(fisher_time, 1)},
        "total_training_time_s": round(total, 1),
        "runs": [{k: v for k, v in r.items() if k != "stages"} |
                 {"stages": [{k: v for k, v in st.items() if k != "history"} for st in r["stages"]]} for r in runs],
    }
    out = out_results.parent / "results_multicrop.json"
    out.write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\nTerminé en {total / 60:.1f} min -> {out}")
    print_summary(runs)


def print_summary(runs):
    seq = runs[0]["sequence"]
    print(f"\n{'chaîne':<18}{'acc moy.':>9}{'oubli moy.':>11}{'oubli max':>10}  contraintes  "
          + " ".join(f"{c[:6]:>7}" for c in seq))
    for r in runs:
        print(f"{r['name']:<18}{r['avg_final_test_acc']:>9.2f}{r['avg_forgetting']:>+11.2f}{r['max_forgetting']:>+10.2f}  "
              f"{'toutes OK' if r['all_constraints_met'] else 'NON      '}   "
              + " ".join(f"{r['final_test_acc'][c]:>7.2f}" for c in seq))


if __name__ == "__main__":
    main()
