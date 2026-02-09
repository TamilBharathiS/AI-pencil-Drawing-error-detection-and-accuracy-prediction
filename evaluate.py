import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

from models.siamese import SiameseNetwork
from utils.dataset_loader import SketchDataset

# -----------------------
# Config
# -----------------------
MODEL_PATH = "siamese_model.pth"
DATASET_PATH = "dataset_split/test"
THRESHOLD = 0.03
BATCH_SIZE = 16

os.makedirs("evaluation", exist_ok=True)

# -----------------------
# Load Dataset
# -----------------------
dataset = SketchDataset(DATASET_PATH)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

# -----------------------
# Load Model
# -----------------------
model = SiameseNetwork()
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

y_true = []
y_pred = []

# -----------------------
# Evaluation Loop
# -----------------------
with torch.no_grad():
    for ref, draw, label in loader:
        f1, f2 = model(ref, draw)
        dist = F.pairwise_distance(f1, f2)

        preds = (dist < THRESHOLD).int()

        y_true.extend(label.numpy().astype(int))
        y_pred.extend(preds.numpy())

# -----------------------
# Metrics
# -----------------------
acc = accuracy_score(y_true, y_pred)
cm = confusion_matrix(y_true, y_pred)
report = classification_report(
    y_true, y_pred,
    target_names=["Dissimilar", "Similar"]
)

# -----------------------
# Save Accuracy
# -----------------------
with open("evaluation/accuracy.txt", "w") as f:
    f.write(f"Accuracy: {acc:.4f}")

# -----------------------
# Save Classification Report
# -----------------------
with open("evaluation/classification_report.txt", "w") as f:
    f.write(report)

# -----------------------
# Save Confusion Matrix
# -----------------------
plt.figure(figsize=(5,4))
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.colorbar()
plt.xticks([0,1], ["Dissimilar", "Similar"])
plt.yticks([0,1], ["Dissimilar", "Similar"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("evaluation/confusion_matrix.png")
plt.close()

print("✅ Evaluation completed. Results saved in /evaluation folder.")
