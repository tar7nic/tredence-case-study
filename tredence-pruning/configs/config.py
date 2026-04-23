"""
config.py
---------
Central configuration for all training, evaluation, and plotting scripts.
Import this module and access its top-level constants directly.
"""

import torch

# ---------------------------------------------------------------------------
# Sparsity regularisation strengths to sweep across.
# Low / Medium / High — chosen to span the accuracy-sparsity trade-off curve.
# ---------------------------------------------------------------------------
LAMBDA_VALUES = [1e-4, 1e-3, 5e-3]

# ---------------------------------------------------------------------------
# Training hyper-parameters
# ---------------------------------------------------------------------------
EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
SPARSITY_THRESHOLD = 1e-2   # gate values below this are treated as "pruned"

# ---------------------------------------------------------------------------
# Infrastructure
# ---------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_DIR = "./data"
RESULTS_DIR = "./results"
