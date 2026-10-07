"""
gradcam.py — Grad-CAM (Gradient-weighted Class Activation Mapping)
Visualise les zones de la feuille qui influencent la décision du modèle.

Même algorithme que web/gradcam.py, mais avec register_full_backward_hook
(register_backward_hook est obsolète) et un overlay sans OpenCV.
"""

import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image


def generate_gradcam(model, tensor, target_layer, target_class=None):
    """
    tensor : (1, 3, H, W) déjà normalisé.
    target_class : None = classe prédite.
    Retourne (cam [h, w] dans [0, 1], probabilités (K,), classe ciblée).
    """
    activations, gradients = [], []
    fwd = target_layer.register_forward_hook(lambda m, inp, out: activations.append(out.detach()))
    bwd = target_layer.register_full_backward_hook(lambda m, g_in, g_out: gradients.append(g_out[0].detach()))
    try:
        model.eval()
        model.zero_grad()
        with torch.enable_grad():
            logits = model(tensor)
            if target_class is None:
                target_class = int(logits[0].argmax())
            logits[0, target_class].backward()
    finally:
        fwd.remove()
        bwd.remove()

    activation = activations[0][0]                    # (C, h, w)
    gradient   = gradients[0][0]                      # (C, h, w)
    weights    = gradient.mean(dim=(1, 2))            # importance de chaque canal
    cam = torch.relu((weights[:, None, None] * activation).sum(0))

    cam = cam.cpu().numpy().astype(np.float32)
    if cam.max() > cam.min():
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    else:
        cam = np.zeros_like(cam)

    probs = torch.softmax(logits.detach()[0], dim=0).cpu().numpy()
    return cam, probs, target_class


def overlay_heatmap(image, cam, alpha=0.45):
    """Superpose la carte (colormap JET) sur l'image PIL d'origine. Retourne une image PIL."""
    image = image.convert("RGB")
    cam_img = Image.fromarray(np.uint8(255 * cam)).resize(image.size, Image.BILINEAR)
    heat = colormaps["jet"](np.asarray(cam_img) / 255.0)[..., :3] * 255
    blended = (1 - alpha) * np.asarray(image, dtype=np.float32) + alpha * heat
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))
