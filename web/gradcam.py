# -------------------------------------------------------------
#  gradcam.py  —  Grad-CAM (Gradient-weighted Class Activation Mapping)
#  Visualise les zones de la feuille qui influencent la decision du CNN
# -------------------------------------------------------------

import numpy as np
import cv2
import io
import base64
from PIL import Image


def generate_gradcam(model, tensor, target_class, target_layer):
    gradients   = []
    activations = []

    def forward_hook(module, inp, output):
        activations.append(output)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    fwd_handle = target_layer.register_forward_hook(forward_hook)
    bwd_handle = target_layer.register_backward_hook(backward_hook)

    model.zero_grad()
    output = model(tensor)

    class_score = output[0, target_class]
    class_score.backward()

    fwd_handle.remove()
    bwd_handle.remove()

    gradient   = gradients[0].squeeze().cpu().detach().numpy()
    activation = activations[0].squeeze().cpu().detach().numpy()

    weights = gradient.mean(axis=(1, 2))
    gradcam = np.zeros(activation.shape[1:], dtype=np.float32)
    for i, w in enumerate(weights):
        gradcam += w * activation[i]

    gradcam = np.maximum(gradcam, 0)
    if gradcam.max() > gradcam.min():
        gradcam = (gradcam - gradcam.min()) / (gradcam.max() - gradcam.min())
    else:
        gradcam = np.zeros_like(gradcam)

    return gradcam


def overlay_heatmap(original_image_pil, gradcam, alpha=0.45):
    img_w, img_h   = original_image_pil.size
    heatmap_resized = cv2.resize(gradcam, (img_w, img_h))
    heatmap_uint8  = np.uint8(255 * heatmap_resized)
    heatmap_color  = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb    = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    img_np  = np.array(original_image_pil.convert("RGB"), dtype=np.float32)
    overlay = (1 - alpha) * img_np + alpha * heatmap_rgb.astype(np.float32)
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    result_pil = Image.fromarray(overlay)
    buffer = io.BytesIO()
    result_pil.save(buffer, format="JPEG", quality=92)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def image_to_base64(pil_image):
    buffer = io.BytesIO()
    pil_image.convert("RGB").save(buffer, format="JPEG", quality=92)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")
