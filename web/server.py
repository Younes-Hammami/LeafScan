"""
server.py — Application LeafScan pour l'agriculteur (API + page web).

L'agriculteur choisit sa culture, prend une photo de la feuille, et reçoit le diagnostic, la confiance,
la carte Grad-CAM et les conseils de traitement (config/classes*.json).

Modèle : un checkpoint multi-têtes (src/multihead.py), choisi dans cet ordre :
  1. la variable d'environnement LEAFSCAN_MODEL (chemin d'un .pth) ;
  2. models/multicrop/meta_top5pct__final.pth   (5 cultures, sortie Kaggle de l'étape 3) ;
  3. models/continual/meta_top1pct__best.pth   (olive + pomme, étape 2).
Seules les cultures présentes dans le checkpoint sont proposées.

Lancement (depuis la racine du projet) :
  .venv\\Scripts\\python web\\server.py
puis ouvrir http://localhost:5001 sur le PC, ou http://<IP du PC>:5001 sur un téléphone connecté au même Wi-Fi.
"""

import base64
import io
import json
import os
import socket
import sys
import threading
from pathlib import Path

import torch
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from gradcam import generate_gradcam, overlay_heatmap  # noqa: E402
from multihead import CropView, gradcam_layer, load_multihead  # noqa: E402
from paths import CROP_CLASS_FILES, MODELS_DIR  # noqa: E402

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
LOW_CONFIDENCE = 60.0          # % : en dessous, on conseille de reprendre la photo
DISPLAY_MAX_SIDE = 640         # taille des images renvoyées au navigateur
CANDIDATES = [MODELS_DIR / "multicrop" / "meta_top5pct__final.pth",
              MODELS_DIR / "continual" / "meta_top1pct__best.pth"]

# Ordre d'affichage et présentation des cultures (les noms affichés sont en français)
CROP_INFO = {
    "olive":  {"label_fr": "Olivier",       "emoji": "🫒"},
    "apple":  {"label_fr": "Pommier",       "emoji": "🍎"},
    "tomato": {"label_fr": "Tomate",        "emoji": "🍅"},
    "grape":  {"label_fr": "Vigne",         "emoji": "🍇"},
    "pepper": {"label_fr": "Poivron",       "emoji": "🫑"},
}


def pick_checkpoint():
    env = os.getenv("LEAFSCAN_MODEL")
    if env:
        path = Path(env)
        if not path.is_file():
            sys.exit(f"LEAFSCAN_MODEL={env} : fichier introuvable")
        return path
    for path in CANDIDATES:
        if path.is_file():
            return path
    sys.exit("Aucun modèle multi-cultures trouvé. Attendus :\n  " + "\n  ".join(map(str, CANDIDATES)) +
             "\n(ou définir LEAFSCAN_MODEL=chemin\\vers\\modele.pth)")


def load_crop_classes(crop_class_ids):
    """Classes (libellés, couleurs, conseils) de chaque culture du checkpoint, dans l'ordre des sorties du modèle."""
    crops = {}
    for crop, ids in crop_class_ids.items():
        if crop not in CROP_CLASS_FILES:
            print(f"  [!] culture '{crop}' sans fichier de classes : ignorée")
            continue
        classes = json.loads(Path(CROP_CLASS_FILES[crop]).read_text(encoding="utf-8"))
        if [c["id"] for c in classes] != list(ids):
            sys.exit(f"Les classes de '{crop}' dans le modèle ({ids}) ne correspondent pas à "
                     f"{CROP_CLASS_FILES[crop]} ({[c['id'] for c in classes]})")
        crops[crop] = classes
    return crops


def to_data_url(img, quality=85):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def shrink(img, max_side=DISPLAY_MAX_SIDE):
    img = img.copy()
    img.thumbnail((max_side, max_side))
    return img


# ─── Chargement du modèle ────────────────────────────────────
CKPT = pick_checkpoint()
print(f"Chargement du modèle : {CKPT}")
MODEL, META = load_multihead(CKPT, "cpu")
CROPS = load_crop_classes(META["crop_class_ids"])
ORDER = [c for c in CROP_INFO if c in CROPS] + [c for c in CROPS if c not in CROP_INFO]
TRANSFORM = transforms.Compose([
    transforms.Resize((META["img_size"], META["img_size"])),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
LOCK = threading.Lock()       # un seul passage dans le modèle à la fois (Flask sert en parallèle)
print(f"Cultures disponibles : {', '.join(ORDER)}")

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024     # photos de téléphone : 20 Mo maximum


@app.get("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


@app.get("/<path:name>")
def static_files(name):
    if name in {"style.css", "script.js", "dashboard.html"}:
        return send_from_directory(WEB_DIR, name)
    return jsonify({"error": "introuvable"}), 404


@app.get("/api/crops")
def crops():
    out = []
    for crop in ORDER:
        info = CROP_INFO.get(crop, {"label_fr": crop, "emoji": "🌿"})
        out.append({"id": crop, **info,
                    "classes": [{"id": c["id"], "label_fr": c["label_fr"]} for c in CROPS[crop]]})
    coming = [{"id": c, **CROP_INFO[c]} for c in CROP_INFO if c not in CROPS]
    return jsonify({"model": CKPT.name, "crops": out, "coming_soon": coming})


@app.post("/api/predict")
def predict():
    crop = request.form.get("crop", "")
    if crop not in CROPS:
        return jsonify({"error": "Culture inconnue ou non disponible dans ce modèle."}), 400
    if "image" not in request.files:
        return jsonify({"error": "Aucune photo reçue."}), 400
    try:
        img = Image.open(request.files["image"].stream)
        img = ImageOps.exif_transpose(img).convert("RGB")      # photos de téléphone : bonne orientation
    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "Ce fichier n'est pas une image lisible."}), 400

    tensor = TRANSFORM(img).unsqueeze(0)
    view = CropView(MODEL, crop)
    with LOCK:
        cam, probs, idx = generate_gradcam(view, tensor, gradcam_layer(MODEL))

    classes = CROPS[crop]
    best = classes[idx]
    confidence = round(float(probs[idx]) * 100, 1)
    display = shrink(img)
    ranking = sorted(({"id": c["id"], "label_fr": c["label_fr"], "color": c["color"],
                       "probability": round(float(p) * 100, 1)} for c, p in zip(classes, probs)),
                     key=lambda r: -r["probability"])
    print(f"  {crop:7s} -> {best['id']} ({confidence} %)")
    return jsonify({
        "crop": crop,
        "crop_label_fr": CROP_INFO.get(crop, {}).get("label_fr", crop),
        "class_id": best["id"],
        "label_fr": best["label_fr"],
        "color": best["color"],
        "healthy": best["id"].lower() == "healthy",
        "confidence": confidence,
        "low_confidence": confidence < LOW_CONFIDENCE,
        "probabilities": ranking,
        "advice_fr": best.get("advice_fr", {}),
        "advice_review": best.get("advice_review",
                                  "Conseils indicatifs, à valider par un agronome avant toute application."),
        "image": to_data_url(display),
        "gradcam": to_data_url(overlay_heatmap(display, cam)),
    })


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "Photo trop lourde (20 Mo maximum)."}), 413


def lan_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))        # aucun paquet envoyé : sert seulement à choisir l'interface
            return s.getsockname()[0]
    except OSError:
        return None


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5001))
    ip = lan_ip()
    print("\n" + "=" * 56)
    print(f"  LeafScan — sur ce PC  : http://localhost:{port}")
    if ip:
        print(f"  sur un téléphone (même Wi-Fi) : http://{ip}:{port}")
    print("=" * 56 + "\n")
    app.run(host=os.getenv("HOST", "0.0.0.0"), port=port, debug=False, threaded=True)
