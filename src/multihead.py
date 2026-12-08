"""
multihead.py — EfficientNet-B0 à backbone partagé et une tête de classification par culture.

    image ──> features (partagé) ──> avgpool ──> heads[crop] ──> logits de la culture choisie

L'agriculteur choisit la culture : seule la tête correspondante est utilisée, donc les classes
de l'olive et de la pomme ne se concurrencent pas. La tête olive est copiée telle quelle depuis
le checkpoint olive (models/best_efficientnet_b0.pth) et n'est jamais entraînée sur les pommes.

BatchNorm gelée : freeze_batchnorm() fige les statistiques (running mean/var) ET les paramètres
affines (gamma/beta) de toutes les BatchNorm du backbone. Le gel survit à model.train() :
train() est surchargée pour remettre ces couches en mode eval.
"""

import torch
import torch.nn as nn
from torchvision import models

MODEL_NAME = "multihead_efficientnet_b0"
FEATURE_DIM = 1280
HEAD_DROPOUT = 0.2      # même tête que torchvision : Dropout(0.2) -> Linear(1280, K)


def make_head(num_classes):
    return nn.Sequential(nn.Dropout(p=HEAD_DROPOUT, inplace=True), nn.Linear(FEATURE_DIM, num_classes))


class MultiHeadNet(nn.Module):
    def __init__(self, crop_classes, pretrained=False):
        """crop_classes : {crop: nombre de classes}, ex. {"olive": 3, "apple": 4}."""
        super().__init__()
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        base = models.efficientnet_b0(weights=weights)
        self.features = base.features
        self.avgpool = base.avgpool
        self.heads = nn.ModuleDict({crop: make_head(k) for crop, k in crop_classes.items()})
        self.bn_frozen = False

    @property
    def crops(self):
        return list(self.heads.keys())

    def add_head(self, crop, num_classes):
        if crop in self.heads:
            raise ValueError(f"Head '{crop}' already exists")
        device = next(self.parameters()).device
        self.heads[crop] = make_head(num_classes).to(device)

    def embed(self, x):
        return torch.flatten(self.avgpool(self.features(x)), 1)

    def forward(self, x, crop):
        return self.heads[crop](self.embed(x))

    # ---------- BatchNorm ----------
    def bn_modules(self):
        return [m for m in self.features.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]

    def freeze_batchnorm(self):
        self.bn_frozen = True
        for bn in self.bn_modules():
            bn.eval()
            for p in bn.parameters():
                p.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        if self.bn_frozen:
            for bn in self.bn_modules():
                bn.eval()
        return self

    # ---------- groupes de paramètres ----------
    def shared_named_parameters(self):
        """Paramètres du backbone partagé, hors BatchNorm (ce sont eux que protège la métaplasticité)."""
        bn_ids = {id(p) for bn in self.bn_modules() for p in bn.parameters()}
        return [(f"features.{n}", p) for n, p in self.features.named_parameters() if id(p) not in bn_ids]

    def set_backbone_trainable(self, trainable):
        for _, p in self.shared_named_parameters():
            p.requires_grad = trainable
        if not self.bn_frozen:
            for bn in self.bn_modules():
                for p in bn.parameters():
                    p.requires_grad = trainable

    def set_heads_trainable(self, crops):
        for crop, head in self.heads.items():
            for p in head.parameters():
                p.requires_grad = crop in crops


class CropView(nn.Module):
    """Vue mono-culture (model(x) -> logits) : pour le Grad-CAM et les fonctions d'évaluation existantes."""

    def __init__(self, model, crop):
        super().__init__()
        self.model, self.crop = model, crop

    def forward(self, x):
        return self.model(x, self.crop)


def gradcam_layer(model):
    return model.features[-1]


# ---------------------------------------------
# CHECKPOINTS
# ---------------------------------------------
def from_olive_checkpoint(path, device="cpu"):
    """
    Construit le MultiHeadNet à partir du checkpoint olive d'origine (format de train_cnn.py) :
    features -> backbone partagé, classifier -> heads["olive"]. Retourne (model, meta olive).
    """
    ckpt = torch.load(path, map_location="cpu")
    if not isinstance(ckpt, dict) or ckpt.get("model_name") != "efficientnet_b0":
        raise ValueError(f"{path} n'est pas un checkpoint efficientnet_b0 de train_cnn.py")
    sd = ckpt["state_dict"]
    model = MultiHeadNet({"olive": len(ckpt["class_ids"])}, pretrained=False)
    new_sd = {k: v for k, v in sd.items() if k.startswith("features.")}
    new_sd.update({k.replace("classifier.", "heads.olive.", 1): v for k, v in sd.items() if k.startswith("classifier.")})
    model.load_state_dict(new_sd, strict=True)
    meta = {k: ckpt[k] for k in ("model_name", "img_size", "class_ids")}
    return model.to(device).eval(), meta


def save_multihead(path, model, img_size, crop_class_ids, extra=None, state_dict=None):
    torch.save({
        "model_name": MODEL_NAME,
        "img_size": img_size,
        "crop_class_ids": {c: list(ids) for c, ids in crop_class_ids.items()},
        "extra": extra or {},
        "state_dict": state_dict if state_dict is not None else model.state_dict(),
    }, path)


def load_multihead(path, device="cpu"):
    ckpt = torch.load(path, map_location="cpu")
    if ckpt.get("model_name") != MODEL_NAME:
        raise ValueError(f"{path} n'est pas un checkpoint {MODEL_NAME}")
    model = MultiHeadNet({c: len(ids) for c, ids in ckpt["crop_class_ids"].items()}, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    meta = {k: ckpt[k] for k in ("img_size", "crop_class_ids", "extra")}
    return model.to(device).eval(), meta
