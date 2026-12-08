"""
train_continual.py — Apprendre les pommes sans oublier l'olive (backbone EfficientNet-B0 partagé, une tête par culture).

Toutes les méthodes partent du même modèle olive (models/best_efficientnet_b0.pth), utilisent les mêmes
splits figés (data/olive/splits.json, data/apple/splits.json), les mêmes augmentations, le même nombre
d'epochs, le même seed et les mêmes réglages Adam. L'optimiseur est recréé à chaque expérience et à
chaque phase (aucun état d'Adam n'est partagé entre expériences).

Méthodes (--methods) :
  naive     fine-tuning ordinaire du backbone (= métaplasticité avec m = 0)
  meta      adaptation guidée par la Fisher, inspirée de la métaplasticité (une expérience par m)
  ewc       Elastic Weight Consolidation, même Fisher (une expérience par λ)
  frozen    backbone figé, seule la tête pomme apprend (aucun oubli possible)
  separate  modèle pomme séparé, initialisé ImageNet (2 modèles au total ; référence haute pour la pomme)

Déroulement d'une expérience : --freeze-epochs epochs tête seule (lr --head-lr), puis backbone + tête pomme
(lr --lr). BatchNorm du backbone gelée (statistiques et gamma/beta) pour toutes les méthodes partant de
l'olive. Nombre d'epochs fixe (pas d'early stopping) : chaque méthode a le même budget.

Choix du checkpoint (validation uniquement, jamais le test) :
  - « contraint »     : meilleur macro-F1 pomme parmi les epochs où l'accuracy olive (val) reste
                        >= référence - --retention-tol points ;
  - « non contraint » : meilleur macro-F1 pomme, sans condition.
  Si aucune epoch ne respecte la contrainte, c'est écrit explicitement et seul le non contraint existe.
Les grilles de m et de λ ont la même taille par défaut et sont départagées par la même règle.

Usage :
  python src/train_continual.py                       # toutes les expériences
  python src/train_continual.py --benchmark           # mesure le temps et estime la durée totale
  python src/train_continual.py --methods naive meta --protect-fracs 0.05

Sorties : models/continual/*.pth, results/continual/*.json|png, results/results_continual.json
"""

import argparse
import copy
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
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from apple_data import load_apple_splits, make_resized_cache, summarize_apple
from data import LeafDataset, build_transforms, load_splits
from metaplasticity import (EWCPenalty, MetaplasticUpdate, calibrate_m, compare_estimators, compute_fisher,
                            compute_fisher_minibatch, importance_stats)
from multihead import MultiHeadNet, from_olive_checkpoint, save_multihead
from paths import (APPLE_DIR, CONTINUAL_MODELS_DIR, CONTINUAL_RESULTS_DIR, CROP_CLASS_FILES, DATA_DIR, MODELS_DIR,
                   RESULTS_DIR, load_classes)

METHODS = ("naive", "meta", "ewc", "frozen", "separate")


def parse_args():
    p = argparse.ArgumentParser(description="Continual learning olive -> apple")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--protect-fracs", nargs="+", type=float, default=[0.01, 0.05, 0.2, 0.5],
                   help="metaplasticity: m chosen so that this share of weights gets <= half its update")
    p.add_argument("--ewc-lambda-mult", nargs="+", type=float, default=[1, 10, 100, 1000],
                   help="EWC: lambda = mult x number of olive images used for the Fisher")
    p.add_argument("--fisher-kind", choices=("empirical", "true"), default="empirical")
    p.add_argument("--fisher-compare", action="store_true",
                   help="also compute true Fisher and the mini-batch approximation, and compare them")
    p.add_argument("--epochs", type=int, default=12, help="total epochs per experiment (fixed, no early stopping)")
    p.add_argument("--freeze-epochs", type=int, default=3, help="head-only warm-up epochs")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--retention-tol", type=float, default=2.0, help="max olive val accuracy drop (points)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--olive-checkpoint", default=str(MODELS_DIR / "best_efficientnet_b0.pth"))
    p.add_argument("--olive-dir", default=str(DATA_DIR))
    p.add_argument("--apple-dir", default=str(APPLE_DIR))
    p.add_argument("--apple-cache", default=None, help="folder for resized apple images (created if needed)")
    p.add_argument("--img-size", type=int, default=None, help="default: the olive checkpoint's (224)")
    p.add_argument("--max-per-split", type=int, default=None, help="smoke tests only: subsample every split")
    p.add_argument("--benchmark", action="store_true", help="time Fisher + 1 epoch, print the projected total, exit")
    p.add_argument("--out-models", default=str(CONTINUAL_MODELS_DIR))
    p.add_argument("--out-results", default=str(CONTINUAL_RESULTS_DIR))
    args = p.parse_args()
    if not 0 <= args.freeze_epochs < args.epochs:
        p.error("need 0 <= --freeze-epochs < --epochs")
    return args


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def class_weights(items, k):
    counts = np.bincount([lbl for _, lbl in items], minlength=k)
    return torch.tensor(len(items) / (k * np.maximum(counts, 1)), dtype=torch.float32)


def subsample(items, n, seed):
    if n is None or len(items) <= n:
        return items
    return sorted(random.Random(seed).sample(items, n))


# ---------------------------------------------
# ÉVALUATION
# ---------------------------------------------
@torch.no_grad()
def predict(model, crop, loader, device):
    model.eval()
    preds, labels, loss_sum = [], [], 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x, crop)
        loss_sum += nn.functional.cross_entropy(out, y, reduction="sum").item()
        preds += out.argmax(1).cpu().tolist()
        labels += y.cpu().tolist()
    return preds, labels, loss_sum / max(len(labels), 1)


def metrics(preds, labels, class_ids):
    k = len(class_ids)
    prec, rec, f1, sup = precision_recall_fscore_support(labels, preds, labels=list(range(k)), zero_division=0)
    acc = float(np.mean(np.array(preds) == np.array(labels))) if labels else 0.0
    return {
        "accuracy": round(acc * 100, 2),
        "macro_f1": round(float(np.mean(f1)) * 100, 2),
        "per_class": {cid: {"precision": round(float(prec[i]) * 100, 2), "recall": round(float(rec[i]) * 100, 2),
                            "f1": round(float(f1[i]) * 100, 2), "support": int(sup[i])}
                      for i, cid in enumerate(class_ids)},
        "confusion_matrix": confusion_matrix(labels, preds, labels=list(range(k))).tolist(),
    }


def evaluate(model, crop, loader, device, class_ids):
    preds, labels, loss = predict(model, crop, loader, device)
    out = metrics(preds, labels, class_ids)
    out["loss"] = round(loss, 4)
    return out


# ---------------------------------------------
# UNE EXPÉRIENCE
# ---------------------------------------------
def make_optimizer(model, lr, wd):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = Adam(params, lr=lr, weight_decay=wd)       # nouvel Adam : aucun état hérité
    return opt, ReduceLROnPlateau(opt, mode="min", patience=2, factor=0.5)


def build_for(method, olive_ckpt, n_apple, device, seed):
    if method == "separate":
        seed_everything(seed)
        model = MultiHeadNet({"apple": n_apple}, pretrained=True)    # ImageNet, BN normale
    else:
        model, _ = from_olive_checkpoint(olive_ckpt)
        seed_everything(seed)                                        # même tête pomme initiale partout
        model.add_head("apple", n_apple)
        model.freeze_batchnorm()
    return model.to(device)


def run_experiment(cfg, ctx):
    """cfg : {name, method, m?, lam?}. ctx : données, Fisher, réglages communs."""
    a = ctx["args"]
    device = ctx["device"]
    model = build_for(cfg["method"], a.olive_checkpoint, len(ctx["apple_ids"]), device, a.seed)
    has_olive = "olive" in model.heads
    criterion = nn.CrossEntropyLoss(weight=ctx["apple_weights"].to(device))
    shared = model.shared_named_parameters()

    update = ewc = None
    if cfg["method"] in ("naive", "meta"):
        update = MetaplasticUpdate(shared, ctx["fisher"], cfg.get("m", 0.0))
    if cfg["method"] == "ewc":
        ewc = EWCPenalty(shared, ctx["fisher"], cfg["lam"])

    hist = {k: [] for k in ("epoch", "phase", "train_loss", "apple_val_loss", "apple_val_acc", "apple_val_macro_f1",
                            "olive_val_acc", "olive_val_macro_f1", "lr", "epoch_time_s")}
    best = {"constrained": None, "unconstrained": None}
    floor = ctx["olive_ref_val"]["accuracy"] - a.retention_tol
    phase = None
    train_loader = ctx["make_apple_train_loader"]()
    t_start = time.time()
    for epoch in range(1, a.epochs + 1):
        new_phase = "head" if (epoch <= a.freeze_epochs or cfg["method"] == "frozen") else "full"
        if new_phase != phase:
            phase = new_phase
            model.set_backbone_trainable(phase == "full")
            model.set_heads_trainable({"apple"})
            opt, sched = make_optimizer(model, a.head_lr if phase == "head" else a.lr, a.weight_decay)
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x, "apple"), y)
            tot += loss.item() * x.size(0)
            n += x.size(0)
            if ewc is not None and phase == "full":
                loss = loss + ewc()
            loss.backward()
            if update is not None and phase == "full":
                update.step(opt)
            else:
                opt.step()
        av = evaluate(model, "apple", ctx["apple_val_loader"], device, ctx["apple_ids"])
        ov = (evaluate(model, "olive", ctx["olive_val_loader"], device, ctx["olive_ids"])
              if has_olive else ctx["olive_ref_val"])                 # modèle séparé : l'olive garde son modèle
        lr = opt.param_groups[0]["lr"]
        sched.step(av["loss"])
        for k, v in (("epoch", epoch), ("phase", phase), ("train_loss", round(tot / n, 4)),
                     ("apple_val_loss", av["loss"]), ("apple_val_acc", av["accuracy"]),
                     ("apple_val_macro_f1", av["macro_f1"]), ("olive_val_acc", ov["accuracy"]),
                     ("olive_val_macro_f1", ov["macro_f1"]), ("lr", lr), ("epoch_time_s", round(time.time() - t0, 1))):
            hist[k].append(v)

        ok = ov["accuracy"] >= floor
        marks = []
        for key, allowed in (("unconstrained", True), ("constrained", ok)):
            if allowed and (best[key] is None or av["macro_f1"] > best[key]["apple_val_macro_f1"]):
                best[key] = {"epoch": epoch, "apple_val_macro_f1": av["macro_f1"], "apple_val_acc": av["accuracy"],
                             "olive_val_acc": ov["accuracy"], "olive_val_macro_f1": ov["macro_f1"],
                             "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
                marks.append("C" if key == "constrained" else "U")
        print(f"  [{cfg['name']}] ep {epoch:>2} {phase:<4} loss {tot / n:.4f} | pomme val acc {av['accuracy']:6.2f} "
              f"F1 {av['macro_f1']:6.2f} | olive val acc {ov['accuracy']:6.2f}{'' if ok else ' (<seuil)'} "
              f"| {time.time() - t0:4.0f}s {'best:' + '+'.join(marks) if marks else ''}", flush=True)

    out = {**{k: v for k, v in cfg.items()}, "history": hist, "train_time_s": round(time.time() - t_start, 1),
           "retention_floor_val_acc": round(floor, 2)}
    if update is not None:
        out["plasticity"] = update.summary()
    out["constraint_met"] = best["constrained"] is not None
    if not out["constraint_met"]:
        print(f"  [{cfg['name']}] AUCUNE epoch ne garde l'accuracy olive (val) >= {floor:.2f} % : "
              f"pas de checkpoint contraint, seul le meilleur non contraint est sauvegardé.")
    same = out["constraint_met"] and best["constrained"]["epoch"] == best["unconstrained"]["epoch"]
    out["same_checkpoint"] = same      # contraint = non contraint (même epoch, un seul fichier)
    out["selections"] = {}
    for key in ("constrained", "unconstrained"):
        b = best[key]
        if b is None:
            continue
        model.load_state_dict(b.pop("state_dict"))
        test = {"apple": evaluate(model, "apple", ctx["apple_test_loader"], device, ctx["apple_ids"]),
                "olive": (evaluate(model, "olive", ctx["olive_test_loader"], device, ctx["olive_ids"])
                          if has_olive else ctx["olive_ref_test"])}
        test["olive_acc_drop"] = round(ctx["olive_ref_test"]["accuracy"] - test["olive"]["accuracy"], 2) + 0.0
        ckpt = ctx["out_models"] / f"{cfg['name']}__{'best' if same else key}.pth"
        crop_ids = {"apple": ctx["apple_ids"], **({"olive": ctx["olive_ids"]} if has_olive else {})}
        save_multihead(ckpt, model, ctx["img_size"], crop_ids, extra={"experiment": cfg, "selection": key, **b})
        out["selections"][key] = {**b, "test": test, "checkpoint": ckpt.name}
        print(f"  [{cfg['name']}] {key:<13} epoch {b['epoch']:>2} -> TEST pomme acc {test['apple']['accuracy']:.2f} "
              f"F1 {test['apple']['macro_f1']:.2f} | olive acc {test['olive']['accuracy']:.2f} "
              f"(oubli {test['olive_acc_drop']:+.2f} pts)")
    (ctx["out_results"] / f"run_{cfg['name']}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False),
                                                                 encoding="utf-8")
    return out


# ---------------------------------------------
# FIGURES
# ---------------------------------------------
def label_of(r):
    if r["method"] == "meta":
        return f"meta top {r['protect_frac']:.0%}"
    if r["method"] == "ewc":
        return f"EWC λ={r['lam']:.3g}"
    return {"naive": "naive (m=0)", "frozen": "backbone figé", "separate": "modèle séparé"}[r["method"]]


# Une couleur par famille de méthodes (nuances pour les valeurs de la grille) : plus de collision
# naive / modèle séparé comme avec la palette tab10 à 10 couleurs pour 11 expériences.
FAMILY_COLORS = {"naive": ["#2563eb"], "separate": ["#7c3aed"], "frozen": ["#6b7280"],
                 "meta": ["#86efac", "#22c55e", "#15803d", "#14532d"], "ewc": ["#fdba74", "#f97316", "#c2410c", "#7c2d12"]}
FAMILY_MARKERS = {"naive": "o", "separate": "D", "frozen": "x", "meta": "s", "ewc": "^"}


def run_style(r, i=0):
    fam = [x for x in RUN_ORDER.get(r["method"], [])]
    shades = FAMILY_COLORS[r["method"]]
    k = fam.index(r["name"]) if r["name"] in fam else 0
    return {"color": shades[min(k, len(shades) - 1)], "marker": FAMILY_MARKERS[r["method"]],
            "ls": "--" if r["method"] == "ewc" else "-"}


RUN_ORDER = {}      # {méthode: [noms des expériences dans l'ordre de la grille]}, rempli par set_run_order()


def set_run_order(runs):
    RUN_ORDER.clear()
    for r in runs:
        RUN_ORDER.setdefault(r["method"], []).append(r["name"])


def plot_curves(runs, ref_val, tol, path):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for i, r in enumerate(runs):
        h = r["history"]
        style = dict(ms=3.5, label=label_of(r), **run_style(r, i))
        axes[0].plot(h["epoch"], h["olive_val_acc"], **style)
        axes[1].plot(h["epoch"], h["apple_val_macro_f1"], **style)
    axes[0].axhline(ref_val, color="black", lw=1, label="olive avant pommes")
    axes[0].axhline(ref_val - tol, color="black", lw=1, ls="--", label=f"seuil (-{tol:g} pts)")
    axes[0].set_title("Oubli : accuracy olive (validation) pendant l'apprentissage des pommes", fontweight="bold")
    axes[1].set_title("Apprentissage : macro-F1 pomme (validation)", fontweight="bold")
    for ax, yl in zip(axes, ("Accuracy olive (%)", "Macro-F1 pomme (%)")):
        ax.set_xlabel("Epoch (pommes)")
        ax.set_ylabel(yl)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower left")
    plt.tight_layout()
    plt.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_tradeoff(runs, ref_test, path):
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    for i, r in enumerate(runs):
        color = run_style(r, i)["color"]
        for key, marker in (("constrained", "o"), ("unconstrained", "x")):
            s = r["selections"].get(key)
            if not s or (key == "unconstrained" and r.get("same_checkpoint")):
                continue        # contraint = non contraint : un seul point
            tag = ("" if r.get("same_checkpoint") else
                   " (contraint)" if key == "constrained" else " (non contraint)")
            ax.scatter(s["test"]["apple"]["macro_f1"], s["test"]["olive"]["accuracy"], marker=marker, s=80,
                       color=color, edgecolors="black", linewidths=0.4, label=f"{label_of(r)}{tag}")
    ax.axhline(ref_test, color="black", lw=1, label="olive avant pommes")
    ax.set_xlabel("Macro-F1 pomme, test (%)  →  apprend mieux")
    ax.set_ylabel("Accuracy olive, test (%)  →  oublie moins")
    ax.set_title("Compromis stabilité / plasticité (test)", fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    plt.tight_layout()
    plt.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_importance(fisher, calib, path):
    v = torch.cat([t.flatten().float().cpu() for t in fisher.values()]).numpy()
    pos = v[v > 0]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.hist(np.log10(pos), bins=120, color="#16a34a", alpha=0.8)
    for i, c in enumerate(sorted(calib, key=lambda c: c["omega_q"])):    # étiquettes en escalier : lisibles
        ax.axvline(np.log10(c["omega_q"]), color="#dc2626", ls="--", lw=1)
        ax.text(np.log10(c["omega_q"]), ax.get_ylim()[1] * (0.97 - 0.13 * i),
                f" top {c['protect_frac']:.0%}\n m={c['m']:.2g}", fontsize=8, va="top", color="#dc2626",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
    ax.set_xlabel("log10(importance Ω)  (Fisher diagonale, olive)")
    ax.set_ylabel("Nombre de poids")
    ax.set_title(f"Distribution de l'importance des {v.size:,} poids partagés ({(v == 0).mean():.1%} à zéro)",
                 fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------
# MAIN
# ---------------------------------------------
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    a = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else None
    out_models, out_results = Path(a.out_models), Path(a.out_results)
    out_models.mkdir(parents=True, exist_ok=True)
    out_results.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}{f' ({gpu})' if gpu else ''} | methods: {a.methods}")

    olive_model, olive_meta = from_olive_checkpoint(a.olive_checkpoint, device)
    olive_ids = [c["id"] for c in load_classes(CROP_CLASS_FILES["olive"])]
    apple_ids = [c["id"] for c in load_classes(CROP_CLASS_FILES["apple"])]
    if olive_meta["class_ids"] != olive_ids:
        sys.exit(f"Olive checkpoint classes {olive_meta['class_ids']} != config/classes.json {olive_ids}")
    img_size = a.img_size or olive_meta["img_size"]

    # ---------- données (splits figés) ----------
    olive_splits, _ = load_splits(a.olive_dir, olive_ids)
    apple_splits, apple_meta = load_apple_splits(a.apple_dir)
    summarize_apple(apple_meta)
    if a.apple_cache:
        make_resized_cache(apple_meta, a.apple_dir, a.apple_cache)
        apple_splits, _ = load_apple_splits(a.apple_dir, image_root=a.apple_cache)
    if a.max_per_split:
        olive_splits = {k: subsample(v, a.max_per_split, a.seed) for k, v in olive_splits.items()}
        apple_splits = {k: subsample(v, a.max_per_split, a.seed) for k, v in apple_splits.items()}
        print(f"[SMOKE] every split subsampled to <= {a.max_per_split} images")

    train_tf, eval_tf = build_transforms(img_size, True), build_transforms(img_size, False)
    pin = device.type == "cuda"

    def loader(items, tf, shuffle, persistent=True):
        # Générateur neuf à chaque appel : même ordre de mélange et mêmes tirages d'augmentation
        # (les workers en dérivent leur seed) pour chaque expérience.
        g = torch.Generator().manual_seed(a.seed)
        return DataLoader(LeafDataset(items, tf), batch_size=a.batch_size, shuffle=shuffle, generator=g,
                          num_workers=a.num_workers, pin_memory=pin,
                          persistent_workers=persistent and a.num_workers > 0)

    ctx = {"args": a, "device": device, "img_size": img_size, "olive_ids": olive_ids, "apple_ids": apple_ids,
           "out_models": out_models, "out_results": out_results,
           "apple_weights": class_weights(apple_splits["train"], len(apple_ids)),
           "make_apple_train_loader": lambda: loader(apple_splits["train"], train_tf, True, persistent=False),
           "apple_val_loader": loader(apple_splits["val"], eval_tf, False),
           "apple_test_loader": loader(apple_splits["test"], eval_tf, False),
           "olive_val_loader": loader(olive_splits["val"], eval_tf, False),
           "olive_test_loader": loader(olive_splits["test"], eval_tf, False)}

    # ---------- référence olive (modèle d'origine, avant les pommes) ----------
    ctx["olive_ref_val"] = evaluate(olive_model, "olive", ctx["olive_val_loader"], device, olive_ids)
    ctx["olive_ref_test"] = evaluate(olive_model, "olive", ctx["olive_test_loader"], device, olive_ids)
    print(f"Olive avant pommes : val acc {ctx['olive_ref_val']['accuracy']:.2f} | test acc "
          f"{ctx['olive_ref_test']['accuracy']:.2f} (macro-F1 {ctx['olive_ref_test']['macro_f1']:.2f})")

    # ---------- importance (Fisher) sur l'olive ----------
    olive_model.freeze_batchnorm()
    shared = olive_model.shared_named_parameters()
    fisher_ds = LeafDataset(olive_splits["train"], eval_tf)
    t0 = time.time()
    fisher, n_fisher = compute_fisher(olive_model, "olive", fisher_ds, shared, device, kind=a.fisher_kind,
                                      seed=a.seed, num_workers=a.num_workers)
    fisher_time = time.time() - t0
    print(f"Fisher ({a.fisher_kind}, par échantillon) sur {n_fisher} images olive : {fisher_time:.0f}s")

    if a.benchmark:
        apple_epoch = run_benchmark_epoch(ctx, a, device)
        n_runs = count_runs(a)
        per_run = a.epochs * apple_epoch
        total = fisher_time * (3 if a.fisher_compare else 1) + n_runs * per_run * 1.1
        print(f"\nBENCHMARK : Fisher {fisher_time:.0f}s | 1 epoch pomme (train + 2 évaluations) {apple_epoch:.0f}s")
        print(f"  {n_runs} expériences x {a.epochs} epochs ≈ {per_run / 60:.1f} min chacune")
        print(f"  Durée totale estimée ≈ {total / 60:.0f} min (+10 % de marge)")
        return

    stats = importance_stats(fisher)
    calib = calibrate_m(fisher, a.protect_fracs)
    torch.save({"kind": a.fisher_kind, "n": n_fisher, "fisher": {k: v.cpu() for k, v in fisher.items()}},
               out_models / f"fisher_olive_{a.fisher_kind}.pt")
    plot_importance(fisher, calib, out_results / "fisher_importance.png")
    print("Importance : " + ", ".join(f"q{q}={v:.3g}" for q, v in stats["quantiles"].items())
          + f" | {stats['frac_zero']:.1%} à zéro")
    for c in calib:
        print(f"  m={c['m']:.4g} protège le top {c['protect_frac']:.0%} (f<0.5 pour {c['frac_f_below_0.5']:.1%} "
              f"des poids, f<0.1 pour {c['frac_f_below_0.1']:.1%}, f moyen {c['mean_f']:.3f})")

    comparison = None
    if a.fisher_compare:
        other_kind = "true" if a.fisher_kind == "empirical" else "empirical"
        other, _ = compute_fisher(olive_model, "olive", fisher_ds, shared, device, kind=other_kind, seed=a.seed,
                                  num_workers=a.num_workers)
        mb = compute_fisher_minibatch(olive_model, "olive", fisher_ds, shared, device, a.batch_size, a.num_workers)
        comparison = {f"{a.fisher_kind}_vs_{other_kind}": compare_estimators(fisher, other),
                      f"{a.fisher_kind}_vs_minibatch": compare_estimators(fisher, mb),
                      "calibration_with_" + other_kind: calibrate_m(other, a.protect_fracs)}
        print("Comparaison des estimateurs :", json.dumps(comparison, indent=1))
    del olive_model
    ctx["fisher"] = {k: v.to(device) for k, v in fisher.items()}

    # ---------- expériences ----------
    configs = []
    for method in a.methods:
        if method == "meta":
            configs += [{"name": f"meta_top{c['protect_frac'] * 100:g}pct", "method": "meta", "m": c["m"],
                         "protect_frac": c["protect_frac"]} for c in calib]
        elif method == "ewc":
            configs += [{"name": f"ewc_x{mult:g}", "method": "ewc", "lam": mult * n_fisher, "lambda_mult": mult}
                        for mult in a.ewc_lambda_mult]
        else:
            configs.append({"name": method, "method": method, **({"m": 0.0} if method == "naive" else {})})

    runs = []
    t_all = time.time()
    for i, cfg in enumerate(configs, 1):
        print(f"\n=== [{i}/{len(configs)}] {cfg['name']} ===", flush=True)
        runs.append(run_experiment(cfg, ctx))
    total_time = time.time() - t_all

    # ---------- choix des meilleurs m et λ (validation, même règle) ----------
    def pick(method, grid_key, grid):
        cands = [r for r in runs if r["method"] == method]
        if not cands:
            return None
        ok = [r for r in cands if r["constraint_met"]]
        pool, key = (ok, "constrained") if ok else (cands, "unconstrained")
        best = max(pool, key=lambda r: r["selections"][key]["apple_val_macro_f1"])
        val = best[grid_key]
        res = {"name": best["name"], grid_key: val, "selection": key, "constraint_met_by_any": bool(ok),
               "at_grid_edge": val in (min(grid), max(grid))}
        if not ok:
            print(f"[{method}] aucune valeur de la grille ne respecte la contrainte olive : choix non contraint.")
        if res["at_grid_edge"] and len(grid) > 1:
            print(f"[{method}] la meilleure valeur ({grid_key}={val:g}) est au bord de la grille : élargir la grille.")
        return res

    chosen = {"meta": pick("meta", "protect_frac", a.protect_fracs),
              "ewc": pick("ewc", "lambda_mult", a.ewc_lambda_mult)}

    set_run_order(runs)
    plot_curves(runs, ctx["olive_ref_val"]["accuracy"], a.retention_tol, out_results / "continual_curves.png")
    plot_tradeoff(runs, ctx["olive_ref_test"]["accuracy"], out_results / "continual_tradeoff.png")

    summary = {
        "method_note": "Fisher-guided, metaplasticity-inspired adaptation (not an exact implementation of "
                       "Laborieux et al. 2021): applied update = f * Adam update, f = 1 - tanh^2(m * Omega), "
                       "Omega = per-sample empirical Fisher diagonal on olive train. Adam moments use unscaled "
                       "gradients; only the applied parameter displacement is scaled.",
        "config": {k: (str(v) if k.endswith(("checkpoint", "dir", "cache")) or k.startswith("out_") else v)
                   for k, v in vars(a).items()} | {"img_size": img_size, "device": device.type, "gpu_name": gpu},
        "data": {"apple": {k: len(v) for k, v in apple_splits.items()},
                 "olive": {k: len(v) for k, v in olive_splits.items()}},
        "olive_reference": {"val": ctx["olive_ref_val"], "test": ctx["olive_ref_test"]},
        "fisher": {"kind": a.fisher_kind, "estimator": "per-sample (batch of 1), model in eval mode",
                   "num_images": n_fisher, "time_s": round(fisher_time, 1), "stats": stats,
                   "m_calibration": calib, "comparison": comparison},
        "chosen_by_validation": chosen,
        "total_training_time_s": round(total_time, 1),
        "runs": [{k: v for k, v in r.items() if k != "history"} for r in runs],
    }
    out = out_results.parent / "results_continual.json"   # défaut : results/results_continual.json
    out.write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\nTerminé en {total_time / 60:.1f} min -> {out}")
    print_table(runs, ctx)


def print_table(runs, ctx):
    ref = ctx["olive_ref_test"]
    print(f"\nOlive avant pommes (test) : acc {ref['accuracy']:.2f} | macro-F1 {ref['macro_f1']:.2f}")
    print(f"{'expérience':<22}{'sélection':<15}{'ep':>3} {'pomme acc':>9} {'pomme F1':>9} {'olive acc':>9} "
          f"{'oubli':>7} {'olive F1':>9}")
    for r in runs:
        if not r["constraint_met"]:
            print(f"{r['name']:<22}{'contraint':<15}  — contrainte olive non respectée")
        for key, s in r["selections"].items():
            if r["same_checkpoint"] and key == "unconstrained":
                continue
            t = s["test"]
            key = "C = NC" if r["same_checkpoint"] else key
            print(f"{r['name']:<22}{key:<15}{s['epoch']:>3} {t['apple']['accuracy']:>9.2f} {t['apple']['macro_f1']:>9.2f} "
                  f"{t['olive']['accuracy']:>9.2f} {0.0 - t['olive_acc_drop']:>+7.2f} {t['olive']['macro_f1']:>9.2f}")


def count_runs(a):
    return sum(len(a.protect_fracs) if m == "meta" else len(a.ewc_lambda_mult) if m == "ewc" else 1
               for m in a.methods)


def run_benchmark_epoch(ctx, a, device):
    """Une epoch complète (backbone dégelé, mise à jour métaplastique) + les deux évaluations de validation."""
    model = build_for("meta", a.olive_checkpoint, len(ctx["apple_ids"]), device, a.seed)
    model.set_backbone_trainable(True)
    model.set_heads_trainable({"apple"})
    shared = model.shared_named_parameters()
    fake = {n: torch.rand_like(p) for n, p in shared}
    update = MetaplasticUpdate(shared, fake, 1.0)
    opt, _ = make_optimizer(model, a.lr, a.weight_decay)
    crit = nn.CrossEntropyLoss()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    model.train()
    for x, y in ctx["make_apple_train_loader"]():
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        crit(model(x, "apple"), y).backward()
        update.step(opt)
    evaluate(model, "apple", ctx["apple_val_loader"], device, ctx["apple_ids"])
    evaluate(model, "olive", ctx["olive_val_loader"], device, ctx["olive_ids"])
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.time() - t0


if __name__ == "__main__":
    main()
