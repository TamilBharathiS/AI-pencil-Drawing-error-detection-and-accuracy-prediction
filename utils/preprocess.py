import cv2
import torch
import numpy as np

def preprocess_for_cnn(img_path, size=224):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise ValueError(f"❌ Image not found or unreadable: {img_path}")

    img = cv2.resize(img, (size, size))
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)  # (1, H, W)

    return torch.tensor(img)
