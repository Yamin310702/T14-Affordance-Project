"""E22's only trainable component and its fixed loss."""
import torch
from torch import nn


class ResidualAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(512, 64)
        self.down = nn.Linear(64, 512)
        nn.init.zeros_(self.down.weight)
        nn.init.zeros_(self.down.bias)

    def forward(self, features):
        return features + self.down(nn.functional.gelu(self.up(features)))


def logits(features, text, scale):
    denominator = features.norm(dim=-1, keepdim=True) @ text.norm(dim=0, keepdim=True)
    return scale * (features @ text) / denominator


def class_weights(counts, device):
    counts = torch.as_tensor(counts, dtype=torch.float64)
    if counts.shape != (19,) or not torch.isfinite(counts).all() or (counts <= 0).any():
        raise ValueError('All 19 classes need finite, positive training support.')
    return (counts.median() / counts).sqrt().clamp(.5, 3).to(device=device, dtype=torch.float32)
