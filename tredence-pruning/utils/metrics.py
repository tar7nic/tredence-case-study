"""
metrics.py
----------
Utility functions for evaluation: accuracy, sparsity, and gate collection.
All functions are pure (no side-effects) and device-agnostic.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader


def compute_accuracy(model: torch.nn.Module, dataloader: DataLoader, device: str) -> float:
    """
    Top-1 classification accuracy over the full *dataloader*.

    Returns
    -------
    float
        Accuracy in [0, 100].
    """
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return 100.0 * correct / total


def compute_sparsity(model: torch.nn.Module, threshold: float = 1e-2) -> float:
    """
    Network-wide sparsity percentage.

    Delegates to the model's own `get_total_sparsity` method so that the
    definition of "pruned" is kept in a single place.
    """
    return model.get_total_sparsity(threshold)


def collect_all_gates(model: torch.nn.Module) -> np.ndarray:
    """
    Returns a 1-D NumPy array containing every gate value (sigmoid outputs)
    across all PrunableLinear layers in the network.

    Used by the plotting scripts to draw gate-distribution histograms.
    """
    gate_tensor = model.get_all_gates()          # shape: (total_weights,)
    return gate_tensor.cpu().numpy()
