from __future__ import annotations

import torch
from torch import nn


class MLPNet(nn.Module):
    def __init__(self, in_channels: int, hidden_dim: int, out_channels: int, dropout: float):
        super().__init__()
        self.lin1 = nn.Linear(in_channels, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_channels)
        self.dropout = nn.Dropout(dropout)

    def get_embeddings(self, data):
        x = self.lin1(data.x)
        x = torch.relu(x)
        x = self.dropout(x)
        return x

    def forward(self, data):
        x = self.get_embeddings(data)
        return self.lin2(x)
