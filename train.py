import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from models.siamese import SiameseNetwork
from utils.dataset_loader import SketchDataset

# --------------------
# Contrastive Loss
# --------------------
def contrastive_loss(f1, f2, label, margin=1.0):
    dist = F.pairwise_distance(f1, f2)
    loss = label * dist.pow(2) + (1 - label) * torch.clamp(margin - dist, min=0).pow(2)
    return loss.mean()

# --------------------
# Dataset & Loader
# --------------------
dataset = SketchDataset("dataset_split/train")
print("Dataset size:", len(dataset))

loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0)

# --------------------
# Model & Optimizer
# --------------------
model = SiameseNetwork()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 20

# --------------------
# Training Loop
# --------------------
for epoch in range(epochs):
    print(f"➡️ Starting epoch {epoch+1}")
    total_loss = 0.0

    for i, (ref, draw, label) in enumerate(loader):
        label = label.float()

        f1, f2 = model(ref, draw)
        loss = contrastive_loss(f1, f2, label)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if i % 10 == 0:
            print(f"   Batch {i+1}, Loss: {loss.item():.4f}")

    avg_loss = total_loss / len(loader)
    print(f"Epoch [{epoch+1}/{epochs}]  Avg Loss: {avg_loss:.4f}")

# --------------------
# Save Model
# --------------------
torch.save(model.state_dict(), "siamese_model.pth")
print("✅ Model saved as siamese_model.pth")
