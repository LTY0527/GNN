from __future__ import annotations

import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import SAGEConv


class GraphSAGENet(nn.Module):
    def __init__(self, in_channels: int, hidden_dim: int, out_channels: int, dropout: float):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, out_channels)
        self.dropout = dropout

    def get_embeddings(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def forward(self, data):
        x = self.get_embeddings(data)
        x = self.conv2(x, data.edge_index)
        return x
