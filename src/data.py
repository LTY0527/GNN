from __future__ import annotations

import torch
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures


def load_planetoid_dataset(name: str, root: str, split: str):
    return Planetoid(root=root, name=name, split=split, transform=NormalizeFeatures())


def get_mask(data, split_name: str, split_index: int = 0) -> torch.Tensor:
    mask = getattr(data, f"{split_name}_mask")
    if mask.dim() == 1:
        return mask
    if mask.dim() != 2:
        raise ValueError(f"Unsupported {split_name}_mask dimension: {mask.shape}")
    if split_index < 0 or split_index >= mask.size(1):
        raise IndexError(
            f"split_index={split_index} is out of range for {split_name}_mask with shape {tuple(mask.shape)}"
        )
    return mask[:, split_index]
