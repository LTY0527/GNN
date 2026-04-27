from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass


@dataclass
class ExperimentConfig:
    model: str = "gcn"
    dataset: str = "Cora"
    data_root: str = "data"
    split: str = "public"
    split_index: int = 0
    edge_perturbation: str = "none"
    edge_swap_ratio: float = 1.0
    hidden_dim: int = 64
    dropout: float = 0.5
    lr: float = 0.01
    weight_decay: float = 5e-4
    epochs: int = 300
    runs: int = 1
    heads: int = 8
    seed: int = 42
    device: str = "auto"
    save_curve: bool = True
    save_tsne: bool = True
    save_confusion_matrix: bool = True
    save_predictions: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def parse_args() -> ExperimentConfig:
    parser = argparse.ArgumentParser(description="Classic GNN comparison.")
    parser.add_argument("--model", choices=["mlp", "gcn", "gat", "graphsage"], default="gcn")
    parser.add_argument("--dataset", choices=["Cora", "CiteSeer", "PubMed"], default="Cora")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--split", choices=["public", "full", "geom-gcn", "random"], default="public")
    parser.add_argument("--split-index", type=int, default=0)
    parser.add_argument("--edge-perturbation", choices=["none", "degree-shuffle"], default="none")
    parser.add_argument("--edge-swap-ratio", type=float, default=1.0)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--save-curve", dest="save_curve", action="store_true")
    parser.add_argument("--no-save-curve", dest="save_curve", action="store_false")
    parser.add_argument("--save-tsne", dest="save_tsne", action="store_true")
    parser.add_argument("--no-save-tsne", dest="save_tsne", action="store_false")
    parser.add_argument("--save-confusion-matrix", dest="save_confusion_matrix", action="store_true")
    parser.add_argument("--no-save-confusion-matrix", dest="save_confusion_matrix", action="store_false")
    parser.add_argument("--save-predictions", action="store_true")
    parser.set_defaults(
        save_curve=True,
        save_tsne=True,
        save_confusion_matrix=True,
    )
    args = parser.parse_args()
    return ExperimentConfig(
        model=args.model,
        dataset=args.dataset,
        data_root=args.data_root,
        split=args.split,
        split_index=args.split_index,
        edge_perturbation=args.edge_perturbation,
        edge_swap_ratio=args.edge_swap_ratio,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        runs=args.runs,
        heads=args.heads,
        seed=args.seed,
        device=args.device,
        save_curve=args.save_curve,
        save_tsne=args.save_tsne,
        save_confusion_matrix=args.save_confusion_matrix,
        save_predictions=args.save_predictions,
    )
