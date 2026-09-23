from dotenv import load_dotenv
import os, sys
from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import io

sys.path.insert(0, os.path.dirname(__file__))
from gradcam import generate_gradcam, overlay_heatmap, image_to_base64

load_dotenv()

# ─── CONFIG ───────────────────────────────────────────────────
MODEL_PATH  = os.path.join(os.path.dirname(__file__), "..", "models", "best_cnn_model.pth")
CATEGORIES  = ["Healthy", "Powdery", "Rust"]
IMAGE_SIZE  = (128, 128)
DEVICE      = torch.device("cpu")

# ─── CNN ARCHITECTURE ─────────────────────────────────────────
class PlantCNN(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2, 2))
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2))
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2))
        self.conv_block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2, 2))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes))

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.conv_block4(x)
        return self.classifier(x)

# ─── LOAD MODEL ───────────────────────────────────────────────
print("Loading CNN model...")
model_cnn = PlantCNN(num_classes=3)
if os.path.exists(MODEL_PATH):
    model_cnn.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    print(f"Model loaded from {MODEL_PATH}")
else:
    print(f"WARNING: model not found at {MODEL_PATH} — using untrained weights")
model_cnn.eval()

# ─── IMAGE TRANSFORM ──────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ─── FLASK APP ────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": "PlantCNN", "classes": CATEGORIES})

@app.route("/predict", methods=["POST"])
def predict():
    """
    POST multipart/form-data — champ 'image' (fichier image).
    Retourne JSON :
      { predicted, category, confidence, probabilities, gradcam_heatmap, original_image }
    """
    if "image" not in request.files:
        return jsonify({"error": "Aucune image fournie (champ 'image' manquant)"}), 400

    try:
        file         = request.files["image"]
        image_bytes  = file.read()
        original_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # ── 1. Prediction (sans gradient) ──
        tensor = transform(original_img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            outputs = model_cnn(tensor)
            probs   = torch.softmax(outputs, dim=1)[0]
            pred_idx = int(probs.argmax().item())

        probabilities = {
            cat: round(float(probs[i]) * 100, 2)
            for i, cat in enumerate(CATEGORIES)
        }

        # ── 2. Grad-CAM (avec gradient) ──
        tensor_gc = transform(original_img).unsqueeze(0).to(DEVICE)
        target_layer = model_cnn.conv_block4[0]   # derniere couche conv
        gradcam_map  = generate_gradcam(model_cnn, tensor_gc, pred_idx, target_layer)
        gradcam_b64  = overlay_heatmap(original_img, gradcam_map)
        original_b64 = image_to_base64(original_img)

        result = {
            "predicted"      : pred_idx,
            "category"       : CATEGORIES[pred_idx],
            "confidence"     : round(float(probs[pred_idx]) * 100, 2),
            "probabilities"  : probabilities,
            "gradcam_heatmap": gradcam_b64,
            "original_image" : original_b64,
        }

        print(f"  -> [{CATEGORIES[pred_idx]}] {result['confidence']}%")
        return jsonify(result)

    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 5001))
    print("\n" + "="*50)
    print(f"  LeafScan CV API  —  http://{host}:{port}")
    print(f"  Classes : {', '.join(CATEGORIES)}")
    print("="*50 + "\n")
    app.run(host=host, port=port, debug=False)
