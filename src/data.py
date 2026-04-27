from __future__ import annotations

import random

import torch
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.utils import coalesce, remove_self_loops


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


def degree_preserving_edge_shuffle(data, seed: int, swap_ratio: float = 1.0):
    if swap_ratio <= 0:
        return data

    edge_index, _ = remove_self_loops(data.edge_index)
    edge_index = coalesce(edge_index)

    undirected_edges = []
    seen = set()
    for src, dst in edge_index.t().tolist():
        if src == dst:
            continue
        edge = (src, dst) if src < dst else (dst, src)
        if edge not in seen:
            seen.add(edge)
            undirected_edges.append(edge)

    if len(undirected_edges) < 2:
        return data

    rng = random.Random(seed)
    edge_set = set(undirected_edges)
    target_swaps = max(1, int(len(undirected_edges) * swap_ratio))
    max_attempts = target_swaps * 20
    completed_swaps = 0
    attempts = 0

    while completed_swaps < target_swaps and attempts < max_attempts:
        attempts += 1
        idx1, idx2 = rng.sample(range(len(undirected_edges)), 2)
        a, b = undirected_edges[idx1]
        c, d = undirected_edges[idx2]

        if len({a, b, c, d}) < 4:
            continue

        if rng.random() < 0.5:
            candidate_1 = (min(a, d), max(a, d))
            candidate_2 = (min(c, b), max(c, b))
        else:
            candidate_1 = (min(a, c), max(a, c))
            candidate_2 = (min(b, d), max(b, d))

        if candidate_1[0] == candidate_1[1] or candidate_2[0] == candidate_2[1]:
            continue
        if candidate_1 == candidate_2:
            continue
        if candidate_1 in edge_set or candidate_2 in edge_set:
            continue

        old_edge_1 = undirected_edges[idx1]
        old_edge_2 = undirected_edges[idx2]
        edge_set.remove(old_edge_1)
        edge_set.remove(old_edge_2)
        edge_set.add(candidate_1)
        edge_set.add(candidate_2)
        undirected_edges[idx1] = candidate_1
        undirected_edges[idx2] = candidate_2
        completed_swaps += 1

    directed_edges = []
    for src, dst in undirected_edges:
        directed_edges.append((src, dst))
        directed_edges.append((dst, src))

    new_edge_index = torch.tensor(directed_edges, dtype=torch.long, device=data.edge_index.device).t().contiguous()
    new_edge_index = coalesce(new_edge_index)
    data.edge_index = new_edge_index
    data.degree_shuffle_swaps = completed_swaps
    data.degree_shuffle_attempts = attempts
    return data
