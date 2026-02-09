import torch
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
ref_path = "reference1.jpg"
draw_path = "user1.jpg"

ref = preprocess_for_cnn(ref_path).unsqueeze(0).to(device)
draw = preprocess_for_cnn(draw_path).unsqueeze(0).to(device)

# --------------------
# Inference
# --------------------
with torch.no_grad():
    f1, f2 = model(ref, draw)
    distance = F.pairwise_distance(f1, f2)

print("Similarity distance:", distance.item())

if distance < 0.03:
    print("Similar sketch")
else:
    print("Dissimilar sketch")


