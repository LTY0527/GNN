from __future__ import annotations

import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv


class GATNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_dim: int,
        out_channels: int,
        dropout: float,
        heads: int = 8,
    ):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_dim, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden_dim * heads, out_channels, heads=1, concat=False, dropout=dropout)
        self.dropout = dropout

    def get_embeddings(self, data):
        x, edge_index = data.x, data.edge_index
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def forward(self, data):
        x = self.get_embeddings(data)
        x = self.conv2(x, data.edge_index)
        return x
