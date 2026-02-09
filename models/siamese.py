import torch.nn as nn
from models.encoder import Encoder

class SiameseNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()

    def forward(self, img1, img2):
        f1 = self.encoder(img1)
        f2 = self.encoder(img2)
        return f1, f2
