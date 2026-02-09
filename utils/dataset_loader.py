import os
import torch
from torch.utils.data import Dataset
from utils.preprocess import preprocess_for_cnn

class SketchDataset(Dataset):
    def __init__(self, root_dir):
        self.pairs = []

        for label, folder in [(1, "similar"), (0, "dissimilar")]:
            class_path = os.path.join(root_dir, folder)

            for pair in os.listdir(class_path):
                pair_path = os.path.join(class_path, pair)

                ref = os.path.join(pair_path, "ref.png")
                draw = os.path.join(pair_path, "draw.png")

                if os.path.exists(ref) and os.path.exists(draw):
                    self.pairs.append((ref, draw, label))
                else:
                    print(f"⚠️ Missing files in {pair_path}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        ref, draw, label = self.pairs[idx]
        return (
            preprocess_for_cnn(ref),
            preprocess_for_cnn(draw),
            torch.tensor(label, dtype=torch.float32)
        )
