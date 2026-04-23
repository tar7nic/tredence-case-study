"""
plot_gates.py
-------------
Visualisation script for gate distributions and the accuracy-sparsity trade-off.

Usage
-----
    python plot_gates.py          # generates all plots under results/plots/
"""

import json
import os
import sys

# Must be set before any library that links OpenMP is imported.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from configs.config import DEVICE, RESULTS_DIR, SPARSITY_THRESHOLD
from model.prunable_layer import SelfPruningNet
from utils.metrics import collect_all_gates


PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")


# ── plot 1 : gate histogram for a single lambda ───────────────────────────────

def plot_gate_distribution(model: SelfPruningNet, lambda_val: float, save_path: str) -> None:
    """
    Histogram of all gate values in the network, with a vertical line at the
    sparsity threshold and an annotation showing the pruned-gate percentage.
    """
    gates = collect_all_gates(model)                      # 1-D numpy array

    below_threshold = (gates < SPARSITY_THRESHOLD).mean() * 100.0

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(gates, bins=100, range=(0.0, 1.0), color="#4C72B0", edgecolor="white",
            linewidth=0.4, alpha=0.85)

    # Threshold marker
    ax.axvline(x=SPARSITY_THRESHOLD, color="#d62728", linestyle="--",
               linewidth=1.8, label=f"Threshold = {SPARSITY_THRESHOLD}")

    # Annotation
    ax.annotate(
        f"{below_threshold:.1f}% of gates\nbelow threshold",
        xy=(SPARSITY_THRESHOLD, ax.get_ylim()[1] * 0.9),
        xytext=(0.12, 0.85),
        textcoords="axes fraction",
        fontsize=10,
        color="#d62728",
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.4),
    )

    ax.set_title(f"Gate Value Distribution (λ={lambda_val})", fontsize=13, fontweight="bold")
    ax.set_xlabel("Gate Value", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved gate distribution → {save_path}")


# ── plot 2 : dual-axis accuracy vs sparsity trade-off ────────────────────────

def plot_lambda_tradeoff(results: list[dict], save_path: str) -> None:
    """
    Dual-axis line plot: left axis = Test Accuracy (blue), right axis = Sparsity (red).
    X-axis uses a log scale over lambda values.
    """
    lambdas    = [r["lambda"]   for r in results]
    accuracies = [r["accuracy"] for r in results]
    sparsities = [r["sparsity"] for r in results]

    fig, ax1 = plt.subplots(figsize=(8, 5))

    color_acc  = "#1f77b4"
    color_spar = "#d62728"

    ax1.set_xscale("log")
    line1, = ax1.plot(lambdas, accuracies, color=color_acc, marker="o",
                      linewidth=2, markersize=7, label="Test Accuracy (%)")
    ax1.set_xlabel("Lambda (λ)", fontsize=11)
    ax1.set_ylabel("Test Accuracy (%)", fontsize=11, color=color_acc)
    ax1.tick_params(axis="y", labelcolor=color_acc)
    ax1.set_ylim(max(0, min(accuracies) - 5), min(100, max(accuracies) + 5))

    ax2 = ax1.twinx()
    line2, = ax2.plot(lambdas, sparsities, color=color_spar, marker="s",
                      linewidth=2, markersize=7, linestyle="--", label="Sparsity Level (%)")
    ax2.set_ylabel("Sparsity Level (%)", fontsize=11, color=color_spar)
    ax2.tick_params(axis="y", labelcolor=color_spar)
    ax2.set_ylim(-5, 105)

    # Combined legend
    lines  = [line1, line2]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, fontsize=10, loc="center right")

    ax1.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.5)
    ax1.set_title("Sparsity vs Accuracy Trade-off", fontsize=13, fontweight="bold")

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved trade-off plot   → {save_path}")


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    summary_path = os.path.join(RESULTS_DIR, "summary.json")
    if not os.path.isfile(summary_path):
        raise FileNotFoundError(
            f"{summary_path} not found. Run 'python train.py' first."
        )

    with open(summary_path) as f:
        results = json.load(f)

    os.makedirs(PLOTS_DIR, exist_ok=True)

    # Per-lambda gate distribution plots
    for r in results:
        lv         = r["lambda"]
        ckpt_path  = os.path.join(RESULTS_DIR, f"model_lambda_{lv}.pt")
        if not os.path.isfile(ckpt_path):
            print(f"  [WARN] Checkpoint missing for λ={lv}, skipping gate plot.")
            continue

        model = SelfPruningNet().to(DEVICE)
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
        model.eval()

        save_path = os.path.join(PLOTS_DIR, f"gate_dist_lambda_{lv}.png")
        plot_gate_distribution(model, lv, save_path)

    # Overall trade-off plot
    tradeoff_path = os.path.join(PLOTS_DIR, "lambda_tradeoff.png")
    plot_lambda_tradeoff(results, tradeoff_path)

    print("\nAll plots generated successfully.")


if __name__ == "__main__":
    main()
