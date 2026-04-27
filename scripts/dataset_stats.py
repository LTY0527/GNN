from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.utils import homophily

DATASETS = ["Cora", "CiteSeer"]

print("Dataset,Nodes,Edges,Features,Classes,Average Degree,Homophily Ratio")

for name in DATASETS:
    dataset = Planetoid(root="data/Planetoid", name=name, transform=NormalizeFeatures())
    data = dataset[0]

    nodes = data.num_nodes
    edges = data.edge_index.size(1)
    features = data.num_node_features
    classes = dataset.num_classes
    avg_degree = edges / nodes
    homo = homophily(data.edge_index, data.y, method="edge")

    print(
        f"{name},"
        f"{nodes},"
        f"{edges},"
        f"{features},"
        f"{classes},"
        f"{avg_degree:.2f},"
        f"{homo:.2f}"
    )
