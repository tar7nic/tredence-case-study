"""
evaluate.py
-----------
Standalone evaluation script.  Loads a saved model checkpoint, recomputes
test accuracy and sparsity, and prints a per-layer sparsity breakdown.

Usage
-----
    python evaluate.py --lambda 1e-3
"""

import argparse
import os
import sys

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from configs.config import (
    BATCH_SIZE,
    DATA_DIR,
    DEVICE,
    RESULTS_DIR,
    SPARSITY_THRESHOLD,
)
from model.prunable_layer import PrunableLinear, SelfPruningNet
from utils.metrics import compute_accuracy, compute_sparsity


_CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
_CIFAR_STD  = (0.2023, 0.1994, 0.2010)


def build_test_loader() -> DataLoader:
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(_CIFAR_MEAN, _CIFAR_STD),
    ])
    test_ds = datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=test_tf)
    return DataLoader(
        test_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=2, pin_memory=True,
    )


def print_per_layer_sparsity(model: SelfPruningNet, threshold: float) -> None:
    """Prints a breakdown table showing sparsity for each PrunableLinear."""
    print(f"\n{'Layer':<30} {'Shape':<22} {'Sparsity (%)':<14}")
    print("-" * 66)
    for name, module in model.named_modules():
        if isinstance(module, PrunableLinear):
            sparsity = module.get_sparsity(threshold) * 100.0
            shape_str = f"{module.out_features}×{module.in_features}"
            print(f"  {name:<28} {shape_str:<22} {sparsity:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved Self-Pruning checkpoint.")
    parser.add_argument(
        "--lambda", dest="lambda_val", type=float, required=True,
        help="Lambda value used during training (e.g. 1e-3).",
    )
    args = parser.parse_args()
    lv = args.lambda_val

    ckpt_path = os.path.join(RESULTS_DIR, f"model_lambda_{lv}.pt")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            f"Run 'python train.py' first, or verify the lambda value."
        )

    print(f"\nLoading checkpoint: {ckpt_path}")
    model = SelfPruningNet().to(DEVICE)
    state = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()

    test_loader = build_test_loader()

    acc      = compute_accuracy(model, test_loader, DEVICE)
    sparsity = compute_sparsity(model, SPARSITY_THRESHOLD)

    print(f"\n{'='*50}")
    print(f"  λ = {lv}")
    print(f"  Test Accuracy  : {acc:.2f}%")
    print(f"  Total Sparsity : {sparsity:.2f}%  (threshold={SPARSITY_THRESHOLD})")
    print(f"{'='*50}")

    print_per_layer_sparsity(model, SPARSITY_THRESHOLD)
    print()


if __name__ == "__main__":
    main()
