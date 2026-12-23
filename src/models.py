"""Architetture confrontate: GRU e Transformer encoder."""
import torch
from torch import nn


class Head(nn.Module):
    """Unisce la rappresentazione della serie con eta' e genere."""

    def __init__(self, hidden: int, static_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden + static_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, h, static):
        return self.net(torch.cat([h, static], dim=-1)).squeeze(-1)


class GRUClassifier(nn.Module):
    def __init__(self, in_dim, static_dim, steps, hidden=64, layers=1, dropout=0.2, heads=None):
        super().__init__()
        self.gru = nn.GRU(
            in_dim, hidden, num_layers=layers, batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)
        self.head = Head(hidden, static_dim, dropout)

    def forward(self, x, static):
        _, h = self.gru(x)
        return self.head(self.drop(h[-1]), static)


class TransformerClassifier(nn.Module):
    def __init__(self, in_dim, static_dim, steps, hidden=64, layers=2, dropout=0.2, heads=4):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.pos = nn.Parameter(torch.randn(1, steps, hidden) * 0.02)
        layer = nn.TransformerEncoderLayer(
            hidden, heads, dim_feedforward=2 * hidden, dropout=dropout,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden)
        self.head = Head(hidden, static_dim, dropout)

    def forward(self, x, static):
        h = self.norm(self.encoder(self.proj(x) + self.pos))
        return self.head(h.mean(dim=1), static)


MODELS = {"gru": GRUClassifier, "transformer": TransformerClassifier}
