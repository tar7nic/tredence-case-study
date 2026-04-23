# Self-Pruning Neural Network on CIFAR-10

> A production-structured Python project demonstrating end-to-end learnable weight pruning via differentiable sigmoid gates and L1 sparsity regularisation.  Submitted as a case study for the AI Engineering Internship at Tredence Analytics.

---

## Project Structure

```
tredence-pruning/
├── model/
│   ├── __init__.py
│   └── prunable_layer.py     # PrunableLinear + SelfPruningNet
├── utils/
│   ├── __init__.py
│   └── metrics.py            # accuracy, sparsity, gate collection
├── configs/
│   └── config.py             # all hyper-parameters and paths
├── train.py                  # full training sweep over lambda values
├── evaluate.py               # standalone checkpoint evaluation
├── plot_gates.py             # gate distribution + trade-off plots
├── report.md                 # technical write-up
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# 1. Clone / navigate to the project root
cd tredence-pruning

# 2. (Optional but recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

Requires Python ≥ 3.10 and PyTorch ≥ 2.0.  
CIFAR-10 is downloaded automatically on first run.

---

## How to Train

```bash
python train.py
```

This sweeps over three lambda values (`1e-4`, `1e-3`, `5e-3`), trains a fresh
`SelfPruningNet` for each, saves checkpoints to `results/`, and writes a
consolidated `results/summary.json`.  Training takes roughly 10–20 minutes on
a modern GPU; expect longer on CPU.

**Output example:**
```
Lambda       Accuracy (%)     Sparsity (%)
------------------------------------------
0.0001       52.14            0.08
0.001        49.37            12.45
0.005        43.62            61.83
```

---

## How to Evaluate

```bash
python evaluate.py --lambda 1e-3
```

Loads `results/model_lambda_0.001.pt`, recomputes test accuracy and total
sparsity, then prints a per-layer breakdown:

```
Layer                          Shape                  Sparsity (%)
------------------------------------------------------------------
  layer1.0                     1024×3072              8.21
  layer2.0                     512×1024               14.03
  layer3.0                     256×512                19.87
  classifier                   10×256                  3.42
```

---

## How to Generate Plots

```bash
python plot_gates.py
```

Reads `results/summary.json` and all saved checkpoints.  Produces:

| File | Description |
|------|-------------|
| `results/plots/gate_dist_lambda_0.0001.png` | Gate histogram for λ=1e-4 |
| `results/plots/gate_dist_lambda_0.001.png`  | Gate histogram for λ=1e-3 |
| `results/plots/gate_dist_lambda_0.005.png`  | Gate histogram for λ=5e-3 |
| `results/plots/lambda_tradeoff.png`          | Dual-axis accuracy vs sparsity curve |

---

## Core Idea

Each weight `w_ij` is multiplied by a learned gate `σ(s_ij)`.  An L1 penalty
on the gate values is added to the cross-entropy loss:

```
L_total = L_CE(logits, labels) + λ · Σ σ(s_ij)
```

L1's constant subgradient `sign(σ(s_ij))` applies uniform shrinkage pressure
regardless of gate magnitude, driving low-utility connections to zero without
requiring any separate pruning phase.  See `report.md` for the full theoretical
treatment.

---

## Connection to Production Model Compression

The gated-weight mechanism implemented here is directly applicable to
compressing large transformer components for efficient deployment.  A single
attention projection layer in an LLM (e.g., a 4096×4096 `q_proj`) can be
wrapped in a `PrunableLinear` and fine-tuned with an L1 gate penalty — the
resulting sparse weight matrix can be stored in CSR format, reducing memory
footprint and enabling sparse matrix-vector products that are 2–5× faster than
dense equivalents on CUDA-capable hardware.  Structured variants of this
approach (gating entire attention heads or FFN neurons) integrate naturally with
`torch.nn.utils.prune` and are compatible with quantisation-aware training
pipelines, making this technique a practical building block for production LLM
serving at reduced inference cost.
