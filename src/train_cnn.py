"""
train_cnn.py — Entraînement du classifieur de feuilles d'olivier.

Usage :
  python src/train_cnn.py --model custom
  python src/train_cnn.py --model efficientnet_b0 --epochs 15

EfficientNet-B0 (pré-entraîné) s'entraîne en deux phases :
  1. --freeze-epochs epochs (défaut 3) : backbone gelé, seul le classifieur
     apprend, à --head-lr (défaut 1e-3) ;
  2. tout le réseau est dégelé et fine-tuné à --lr (défaut 1e-4).
L'early stopping sur la val loss n'agit qu'en phase 2.

Sorties :
  models/best_<model>.pth            checkpoint (meilleure val loss)
  results/results_<model>.json       à charger dans web/dashboard.html
  results/training_curves_<model>.png, results/confusion_matrix_<model>.png
"""

import argparse
import json
import random
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from data import LeafDataset, build_transforms, load_splits, summarize
from model import (DEFAULT_IMG_SIZE, MODEL_NAMES, backbone_frozen, build_model, has_pretrained_backbone,
                   load_checkpoint, save_checkpoint, set_backbone_trainable)
from paths import DATA_DIR, MODELS_DIR, RESULTS_DIR, load_classes

DEFAULT_LR = {"custom": 1e-3, "efficientnet_b0": 1e-4}


def parse_args():
    p = argparse.ArgumentParser(description="Train the olive leaf classifier")
    p.add_argument("--model", choices=MODEL_NAMES, default="custom")
    p.add_argument("--img-size", type=int, default=None,
                   help="default: 128 for custom, 224 for efficientnet_b0")
    p.add_argument("--epochs", type=int, default=30, help="maximum epochs (early stopping may stop sooner)")
    p.add_argument("--patience", type=int, default=5, help="early stopping patience on val loss")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=None,
                   help="full-network learning rate. default: 1e-3 custom, 1e-4 efficientnet_b0")
    p.add_argument("--freeze-epochs", type=int, default=3,
                   help="efficientnet_b0: epochs with frozen backbone before fine-tuning (0 disables)")
    p.add_argument("--head-lr", type=float, default=1e-3, help="classifier learning rate while frozen")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes (0 = main process)")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--rebuild-splits", action="store_true", help="recompute data/olive/splits.json")
    p.add_argument("--no-pretrained", action="store_true", help="efficientnet_b0 without ImageNet weights")
    args = p.parse_args()
    args.img_size = args.img_size or DEFAULT_IMG_SIZE[args.model]
    args.lr = args.lr or DEFAULT_LR[args.model]
    # Geler n'a de sens que pour un backbone pré-entraîné
    if not has_pretrained_backbone(args.model) or args.no_pretrained:
        args.freeze_epochs = 0
    if args.freeze_epochs < 0:
        p.error("--freeze-epochs must be >= 0")
    return args


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def class_weights(items, num_classes):
    """Poids inverses de la fréquence : N / (K * n_c)."""
    counts = np.bincount([lbl for _, lbl in items], minlength=num_classes)
    if (counts == 0).any():
        raise ValueError(f"A class has no training images: {counts.tolist()}")
    return torch.tensor(len(items) / (num_classes * counts), dtype=torch.float32)


def make_optimizer(model, lr, patience):
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = Adam(params, lr=lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=max(1, patience // 2), factor=0.5)
    return optimizer, scheduler


def train_one_epoch(model, loader, optimizer, criterion, device, frozen_backbone=None):
    model.train()
    if frozen_backbone is not None:
        frozen_backbone.eval()      # BatchNorm du backbone gelé : statistiques ImageNet inchangées
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_loss += criterion(outputs, labels).item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
    return total_loss / total, correct / total, all_preds, all_labels


def plot_curves(history, path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, key, title, ylabel in [(axes[0], "loss", "Loss par Epoch", "Loss"),
                                   (axes[1], "acc", "Accuracy par Epoch", "Accuracy (%)")]:
        ax.plot(epochs, history[f"train_{key}"], label="Train", marker="o", color="#E74C3C")
        ax.plot(epochs, history[f"val_{key}"], label="Validation", marker="o", color="#3498DB")
        if "full" in history["phase"] and "frozen" in history["phase"]:
            unfreeze = history["phase"].index("full") + 0.5
            ax.axvline(unfreeze, color="grey", linestyle="--", alpha=0.7, label="Dégel du backbone")
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_confusion(cm, labels, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title("Matrice de Confusion – Test Set", fontsize=14, fontweight="bold")
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    sys.stdout.reconfigure(encoding="utf-8")   # accents lisibles même redirigé vers un fichier
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    classes = load_classes()
    ids = [c["id"] for c in classes]
    K = len(ids)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else None
    print(f"Using device: {device}{f' ({gpu_name})' if gpu_name else ''} | model: {args.model} | "
          f"img_size: {args.img_size} | num_workers: {args.num_workers}")

    # ---------- données ----------
    splits, meta = load_splits(args.data_dir, ids, args.val_frac, args.seed, args.rebuild_splits)
    summarize(meta, ids)
    train_tf = build_transforms(args.img_size, train=True)
    eval_tf  = build_transforms(args.img_size, train=False)
    loader = lambda items, tf, shuffle: DataLoader(
        LeafDataset(items, tf), batch_size=args.batch_size, shuffle=shuffle,
        num_workers=args.num_workers, pin_memory=device.type == "cuda")
    train_loader = loader(splits["train"], train_tf, True)
    val_loader   = loader(splits["val"],   eval_tf,  False)
    test_loader  = loader(splits["test"],  eval_tf,  False)

    # ---------- modèle ----------
    model = build_model(args.model, K, args.img_size, pretrained=not args.no_pretrained).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total paramètres entraînables : {total_params:,}")

    weights = class_weights(splits["train"], K)
    print("Class weights : " + ", ".join(f"{c}={w:.3f}" for c, w in zip(ids, weights.tolist())))
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))

    if args.freeze_epochs:
        set_backbone_trainable(model, args.model, False)
        optimizer, scheduler = make_optimizer(model, args.head_lr, args.patience)
        head_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Phase 1 : backbone gelé pendant {args.freeze_epochs} epochs, classifieur seul "
              f"({head_params:,} paramètres) à lr {args.head_lr:g}")
        if args.freeze_epochs >= args.epochs:
            print(f"[WARN] --freeze-epochs ({args.freeze_epochs}) >= --epochs ({args.epochs}) : "
                  f"le backbone ne sera jamais dégelé.")
    else:
        optimizer, scheduler = make_optimizer(model, args.lr, args.patience)

    ckpt_path = MODELS_DIR / f"best_{args.model}.pth"

    # ---------- entraînement + early stopping sur la val loss ----------
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": [], "phase": [],
               "epoch_time_s": []}
    train_start = time.time()
    best_val_loss, best_val_acc, best_epoch, bad_epochs = float("inf"), 0.0, 0, 0

    print("\n" + "=" * 72)
    print(f"{'Epoch':^7} {'Train Loss':^11} {'Train Acc':^10} {'Val Loss':^10} {'Val Acc':^9} {'LR':^9} {'Time':^6}")
    print("=" * 72)
    for epoch in range(1, args.epochs + 1):
        if args.freeze_epochs and epoch == args.freeze_epochs + 1:
            set_backbone_trainable(model, args.model, True)
            optimizer, scheduler = make_optimizer(model, args.lr, args.patience)
            bad_epochs = 0
            print(f"{'-' * 20} Phase 2 : réseau complet dégelé, lr {args.lr:g} {'-' * 20}")

        frozen = backbone_frozen(model, args.model)
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device,
                                                frozen_backbone=model.features if frozen else None)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["train_acc"].append(round(train_acc * 100, 2))
        history["val_acc"].append(round(val_acc * 100, 2))
        history["lr"].append(lr)
        history["phase"].append("frozen" if frozen else "full")
        history["epoch_time_s"].append(round(time.time() - t0, 1))

        improved = val_loss < best_val_loss
        print(f"{epoch:^7} {train_loss:^11.4f} {train_acc*100:^9.2f}% {val_loss:^10.4f} {val_acc*100:^8.2f}% "
              f"{lr:^9.1e} {time.time()-t0:^5.0f}s{'  [OK] best' if improved else ''}")

        if improved:
            best_val_loss, best_val_acc, best_epoch, bad_epochs = val_loss, val_acc, epoch, 0
            save_checkpoint(ckpt_path, model, args.model, args.img_size, ids)
        elif not frozen:    # pas d'early stopping pendant la phase gelée
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping : val loss sans amélioration depuis {args.patience} epochs.")
                break
    training_time = time.time() - train_start
    print("=" * 72)
    print(f"Temps d'entraînement : {training_time/60:.1f} min")
    print(f"[BEST] epoch {best_epoch} | val loss {best_val_loss:.4f} | val acc {best_val_acc*100:.2f}%")
    print(f"Modèle sauvegardé -> {ckpt_path}")

    # ---------- évaluation finale sur le test set ----------
    model, _ = load_checkpoint(ckpt_path, device)
    test_loss, test_acc, preds, labels = evaluate(model, test_loader, criterion, device)
    print(f"\n[STATS] Test Accuracy : {test_acc*100:.2f}%")
    print(f"[LOSS]  Test Loss     : {test_loss:.4f}\n")
    print(classification_report(labels, preds, labels=list(range(K)), target_names=ids, zero_division=0))

    cm = confusion_matrix(labels, preds, labels=list(range(K)))
    prec, rec, f1, support = precision_recall_fscore_support(labels, preds, labels=list(range(K)), zero_division=0)

    plot_curves(history, RESULTS_DIR / f"training_curves_{args.model}.png")
    plot_confusion(cm, [c["label_fr"] for c in classes], RESULTS_DIR / f"confusion_matrix_{args.model}.png")

    # ---------- results.json (format attendu par web/dashboard.html) ----------
    results = {
        "model": args.model,
        "categories": ids,
        "test": {
            "accuracy": round(test_acc * 100, 2),
            "loss": round(test_loss, 4),
            "best_val_accuracy": round(best_val_acc * 100, 2),
            "best_val_loss": round(best_val_loss, 4),
            "best_epoch": best_epoch,
        },
        "config": {
            "model": args.model,
            "epochs": len(history["train_loss"]),
            "max_epochs": args.epochs,
            "early_stopping_patience": args.patience,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "freeze_epochs": args.freeze_epochs,
            "head_learning_rate": args.head_lr if args.freeze_epochs else None,
            "image_size": [args.img_size, args.img_size],
            "device": device.type,
            "gpu_name": gpu_name,
            "num_workers": args.num_workers,
            "training_time_s": round(training_time, 1),
            "num_train": len(splits["train"]),
            "num_val": len(splits["val"]),
            "num_test": len(splits["test"]),
            "num_excluded": len(meta["excluded"]),
            "val_source": meta["val_source"],
            "total_params": total_params,
            "pretrained": args.model != "custom" and not args.no_pretrained,
            "class_weights": [round(w, 4) for w in weights.tolist()],
            "seed": args.seed,
        },
        "history": history,
        "confusion_matrix": cm.tolist(),
        "per_class": {
            cid: {
                "precision": round(float(prec[i]) * 100, 2),
                "recall":    round(float(rec[i]) * 100, 2),
                "f1":        round(float(f1[i]) * 100, 2),
                "support":   int(support[i]),
            } for i, cid in enumerate(ids)
        },
    }
    out = RESULTS_DIR / f"results_{args.model}.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Résultats -> {out}")


if __name__ == "__main__":
    main()
