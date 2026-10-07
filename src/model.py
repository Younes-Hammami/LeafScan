"""
model.py — Architectures (CNN from scratch + EfficientNet-B0) et checkpoints.
"""

import torch
import torch.nn as nn
from torchvision import models

MODEL_NAMES      = ("custom", "efficientnet_b0")
DEFAULT_IMG_SIZE = {"custom": 128, "efficientnet_b0": 224}


# ---------------------------------------------
# CNN FROM SCRATCH
# ---------------------------------------------
class PlantCNN(nn.Module):
    def __init__(self, num_classes=3, img_size=128):
        super().__init__()
        if img_size % 16:
            raise ValueError(f"img_size must be a multiple of 16 (4 MaxPool layers), got {img_size}")

        self.conv_block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2, 2))      # S -> S/2
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2))      # -> S/4
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2))     # -> S/8
        self.conv_block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2, 2))     # -> S/16

        feat = img_size // 16
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * feat * feat, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes))      # logits (Softmax inclus dans CrossEntropyLoss)

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.conv_block4(x)
        return self.classifier(x)


# ---------------------------------------------
# FACTORY
# ---------------------------------------------
def build_model(name, num_classes, img_size=None, pretrained=True):
    if name == "custom":
        return PlantCNN(num_classes=num_classes, img_size=img_size or DEFAULT_IMG_SIZE["custom"])

    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features          # 1280
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(f"Unknown model '{name}'. Choices: {MODEL_NAMES}")


def has_pretrained_backbone(name):
    return name == "efficientnet_b0"


def set_backbone_trainable(model, name, trainable):
    """Gèle / dégèle le backbone pré-entraîné (le classifieur reste entraînable)."""
    if not has_pretrained_backbone(name):
        raise ValueError(f"Model '{name}' has no pretrained backbone to freeze")
    for p in model.features.parameters():
        p.requires_grad = trainable


def backbone_frozen(model, name):
    return has_pretrained_backbone(name) and not any(p.requires_grad for p in model.features.parameters())


def get_gradcam_layer(model, name):
    """Dernière couche convolutive, utilisée comme cible du Grad-CAM."""
    if name == "custom":
        return model.conv_block4[0]
    if name == "efficientnet_b0":
        return model.features[-1]           # Conv 1x1 320->1280 + BN + SiLU
    raise ValueError(f"Unknown model '{name}'. Choices: {MODEL_NAMES}")


# ---------------------------------------------
# CHECKPOINTS
# ---------------------------------------------
def save_checkpoint(path, model, name, img_size, class_ids):
    torch.save({
        "model_name": name,
        "img_size":   img_size,
        "class_ids":  list(class_ids),
        "state_dict": model.state_dict(),
    }, path)


def load_checkpoint(path, device="cpu"):
    """
    Retourne (model, meta). meta = {model_name, img_size, class_ids}.
    Accepte aussi un ancien fichier qui ne contient qu'un state_dict (CNN custom 128x128).
    """
    ckpt = torch.load(path, map_location=device)
    if "state_dict" in ckpt:
        meta = {k: ckpt[k] for k in ("model_name", "img_size", "class_ids")}
        state_dict = ckpt["state_dict"]
    else:   # ancien format : state_dict brut de PlantCNN
        state_dict = ckpt
        num_classes = state_dict["classifier.7.weight"].shape[0]
        meta = {"model_name": "custom", "img_size": 128, "class_ids": None,
                "num_classes": num_classes}

    num_classes = len(meta["class_ids"]) if meta["class_ids"] else meta["num_classes"]
    model = build_model(meta["model_name"], num_classes, meta["img_size"], pretrained=False)
    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model, meta
