import os

BASE = "dataset"

for root, _, files in os.walk(BASE):
    for f in files:
        if f not in ["ref.png", "draw.png"]:
            os.remove(os.path.join(root, f))

print("✅ Cleaned all extra files!")
""" import torch
import torch.nn.functional as F
from models.siamese import SiameseNetwork
from utils.preprocess import preprocess_for_cnn

from visualize_error import draw_correct_strokes

# --------------------
# Load model
# --------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SiameseNetwork().to(device)
model.load_state_dict(torch.load("siamese_model.pth", map_location=device))
model.eval()

print("✅ Model loaded successfully")

# --------------------
# Load images
# --------------------
ref_path = "lip1.jpg"
draw_path = "dlip.jpg"

ref = preprocess_for_cnn(ref_path).unsqueeze(0).to(device)
draw = preprocess_for_cnn(draw_path).unsqueeze(0).to(device)

# --------------------
# Inference
# --------------------
with torch.no_grad():
    f1, f2 = model(ref, draw)
    distance = F.pairwise_distance(f1, f2)

print("Similarity distance:", distance.item())

if distance < 0.4:
    print("Similar sketch")
else:
    print("Dissimilar sketch")

output_path = draw_correct_strokes("ref.png", "draw.png")
"""