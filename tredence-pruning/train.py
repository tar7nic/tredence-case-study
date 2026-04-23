"""
train.py
--------
Full training pipeline for the Self-Pruning Network on CIFAR-10.

Usage
-----
    python train.py

For each lambda in LAMBDA_VALUES the script:
  1. Builds a fresh SelfPruningNet.
  2. Trains it with a combined cross-entropy + L1-gate sparsity loss.
  3. Saves the model checkpoint.
  4. Writes a summary JSON for downstream analysis/plotting.
"""

import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

# ── reproducibility ─────────────────────────────────────────────────────────
torch.manual_seed(42)
np.random.seed(42)

# ── project imports ──────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from configs.config import (
    BATCH_SIZE,
    DATA_DIR,
    DEVICE,
    EPOCHS,
    LAMBDA_VALUES,
    LEARNING_RATE,
    RESULTS_DIR,
    SPARSITY_THRESHOLD,
    WEIGHT_DECAY,
)
from model.prunable_layer import PrunableLinear, SelfPruningNet
from utils.metrics import compute_accuracy, compute_sparsity


# ── data ─────────────────────────────────────────────────────────────────────

_CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
_CIFAR_STD  = (0.2023, 0.1994, 0.2010)


def build_dataloaders() -> tuple[DataLoader, DataLoader]:
    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(_CIFAR_MEAN, _CIFAR_STD),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(_CIFAR_MEAN, _CIFAR_STD),
    ])

    train_ds = datasets.CIFAR10(DATA_DIR, train=True,  download=True, transform=train_tf)
    test_ds  = datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=test_tf)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=2, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=2, pin_memory=True,
    )
    return train_loader, test_loader


# ── training step ─────────────────────────────────────────────────────────────

def train_one_epoch(
    model: SelfPruningNet,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    lambda_val: float,
    device: str,
    verify_gate_grad: bool = False,
) -> tuple[float, float, float]:
    """
    Single epoch of training.

    The sparsity loss is computed directly from sigmoid(gate_scores) so that
    gradients flow through the sigmoid and reach gate_scores during backprop.

    Parameters
    ----------
    verify_gate_grad:
        When True (first epoch only), asserts that gate_scores.grad is
        non-None after the first backward pass to confirm gradient flow.

    Returns
    -------
    (avg_total_loss, avg_cls_loss, avg_sparsity_loss)
    """
    model.train()
    criterion = nn.CrossEntropyLoss()

    total_loss_sum = 0.0
    cls_loss_sum   = 0.0
    spar_loss_sum  = 0.0

    grad_verified = False

    pbar = tqdm(train_loader, desc="  train", leave=False, dynamic_ncols=True)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        cls_loss = criterion(logits, labels)

        # L1 penalty directly on sigmoid(gate_scores) — keeps gradients alive.
        sparsity_loss = sum(
            torch.sigmoid(m.gate_scores).sum()
            for m in model.modules()
            if isinstance(m, PrunableLinear)
        )

        loss = cls_loss + lambda_val * sparsity_loss
        loss.backward()

        # ── gradient-flow sanity check (first backward of first epoch) ──────
        if verify_gate_grad and not grad_verified:
            for m in model.modules():
                if isinstance(m, PrunableLinear):
                    assert m.gate_scores.grad is not None, (
                        "gate_scores.grad is None — gradient is not flowing "
                        "through the sparsity loss. Check the computation graph."
                    )
                    grad_verified = True
                    break

        optimizer.step()

        total_loss_sum += loss.item()
        cls_loss_sum   += cls_loss.item()
        spar_loss_sum  += sparsity_loss.item()

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    n = len(train_loader)
    return total_loss_sum / n, cls_loss_sum / n, spar_loss_sum / n


# ── experiment runner ─────────────────────────────────────────────────────────

def run_experiment(lambda_val: float, train_loader: DataLoader, test_loader: DataLoader) -> dict:
    """
    Train a fresh SelfPruningNet for one (lambda, EPOCHS) combination.

    Saves the model checkpoint to results/model_lambda_{val}.pt and returns
    a summary dict ready for JSON serialisation.
    """
    print(f"\n{'='*60}")
    print(f"  λ = {lambda_val}  |  device = {DEVICE}  |  epochs = {EPOCHS}")
    print(f"{'='*60}")

    model = SelfPruningNet().to(DEVICE)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    for epoch in range(1, EPOCHS + 1):
        verify = (epoch == 1)          # check grad flow only on the first epoch
        avg_total, avg_cls, avg_spar = train_one_epoch(
            model, optimizer, train_loader, lambda_val, DEVICE,
            verify_gate_grad=verify,
        )
        scheduler.step()

        print(
            f"  Epoch {epoch:02d}/{EPOCHS}"
            f" | Loss: {avg_total:.4f}"
            f" | Cls: {avg_cls:.4f}"
            f" | Sparsity Loss: {avg_spar:.2f}"
        )

    # ── post-training evaluation ───────────────────────────────────────────
    final_acc     = compute_accuracy(model, test_loader, DEVICE)
    final_sparsity = compute_sparsity(model, SPARSITY_THRESHOLD)

    print(f"\n  ► Test Accuracy : {final_acc:.2f}%")
    print(f"  ► Sparsity      : {final_sparsity:.2f}%")

    # ── checkpoint ────────────────────────────────────────────────────────
    os.makedirs(RESULTS_DIR, exist_ok=True)
    ckpt_name = f"model_lambda_{lambda_val}.pt"
    ckpt_path = os.path.join(RESULTS_DIR, ckpt_name)
    torch.save(model.state_dict(), ckpt_path)
    print(f"  ► Checkpoint saved → {ckpt_path}")

    return {
        "lambda":   lambda_val,
        "accuracy": round(final_acc, 4),
        "sparsity": round(final_sparsity, 4),
    }


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    train_loader, test_loader = build_dataloaders()

    all_results = []
    for lv in LAMBDA_VALUES:
        result = run_experiment(lv, train_loader, test_loader)
        all_results.append(result)

    summary_path = os.path.join(RESULTS_DIR, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSummary written → {summary_path}")

    # ── console summary table ──────────────────────────────────────────────
    print(f"\n{'Lambda':<12} {'Accuracy (%)':<16} {'Sparsity (%)':<14}")
    print("-" * 42)
    for r in all_results:
        print(f"{r['lambda']:<12} {r['accuracy']:<16.2f} {r['sparsity']:<14.2f}")


if __name__ == "__main__":
    main()
