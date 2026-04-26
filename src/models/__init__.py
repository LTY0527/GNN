from .gat import GATNet
from .gcn import GCNNet
from .graphsage import GraphSAGENet
from .mlp import MLPNet


def build_model(config, dataset):
    in_channels = dataset.num_features
    out_channels = dataset.num_classes

    if config.model == "mlp":
        return MLPNet(in_channels, config.hidden_dim, out_channels, config.dropout)
    if config.model == "gcn":
        return GCNNet(in_channels, config.hidden_dim, out_channels, config.dropout)
    if config.model == "gat":
        return GATNet(
            in_channels,
            config.hidden_dim,
            out_channels,
            config.dropout,
            heads=config.heads,
        )
    if config.model == "graphsage":
        return GraphSAGENet(in_channels, config.hidden_dim, out_channels, config.dropout)
    raise ValueError(f"Unknown model: {config.model}")
