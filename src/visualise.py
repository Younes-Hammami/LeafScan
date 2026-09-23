import os
import random
import matplotlib.pyplot as plt
from PIL import Image

# Chemin vers le dataset (à adapter)
train_path = "./data/Train/Train"

categories = ["Healthy", "Powdery", "Rust"]
n_images = 5

fig, axes = plt.subplots(len(categories), n_images, figsize=(15, 9))
fig.suptitle("Plant Disease Dataset – 5 images par catégorie", 
             fontsize=16, fontweight="bold", fontfamily="serif", y=1.02)

for row, category in enumerate(categories):
    folder = os.path.join(train_path, category)
    files = [f for f in os.listdir(folder) if f.endswith((".jpg", ".png"))]
    selected = random.sample(files, min(n_images, len(files)))

    for col, fname in enumerate(selected):
        img_path = os.path.join(folder, fname)
        img = Image.open(img_path).convert("RGB")

        ax = axes[row][col]
        ax.imshow(img)
        ax.axis("off")

        if col == 0:
            ax.set_ylabel(category, fontsize=13, fontweight="bold",
                          fontfamily="serif", rotation=90, labelpad=10)
            ax.yaxis.set_visible(True)
            ax.tick_params(left=False, labelleft=True)

plt.tight_layout()
plt.savefig("plant_disease_samples.png", dpi=150, bbox_inches="tight")
plt.show()