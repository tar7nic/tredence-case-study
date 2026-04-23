"""
prunable_layer.py
-----------------
Custom gated-weight linear layer and the full SelfPruningNet.

Each PrunableLinear layer owns a learnable gate_scores tensor whose sigmoid
values act as continuous soft masks on the weight matrix.  During training,
an L1 penalty on those sigmoid values (the "gates") drives low-importance
connections toward zero without any hard binarisation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that wraps each weight with a
    learnable scalar gate.  The gate is the sigmoid of a raw score, so it
    lives in (0, 1).  An L1 sparsity penalty on the gates encourages them
    to approach 0, effectively pruning the corresponding weights.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight and bias — same shapes as nn.Linear.
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

        # One gate score per weight element; initialised to 1 so that
        # sigmoid(1) ≈ 0.73, meaning gates start open but have room to close.
        self.gate_scores = nn.Parameter(torch.ones(out_features, in_features))

        nn.init.kaiming_uniform_(self.weight, a=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)

    def get_sparsity(self, threshold: float = 1e-2) -> float:
        """Fraction of gates whose value is below *threshold*."""
        gates = torch.sigmoid(self.gate_scores).detach()
        below = (gates < threshold).float().sum()
        return (below / gates.numel()).item()

    def get_gates(self) -> torch.Tensor:
        """Returns the detached gate tensor (values in (0, 1))."""
        return torch.sigmoid(self.gate_scores).detach()


class SelfPruningNet(nn.Module):
    """
    Four-hidden-layer MLP for CIFAR-10 classification.

    Architecture (widths):  3072 → 1024 → 512 → 256 → 10
    Each linear transform is a PrunableLinear followed by BatchNorm + ReLU.
    """

    def __init__(self):
        super().__init__()

        def _block(in_f: int, out_f: int) -> nn.Sequential:
            return nn.Sequential(
                PrunableLinear(in_f, out_f),
                nn.BatchNorm1d(out_f),
                nn.ReLU(inplace=True),
            )

        self.layer1 = _block(3072, 1024)
        self.layer2 = _block(1024, 512)
        self.layer3 = _block(512, 256)
        self.classifier = PrunableLinear(256, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)       # flatten: (B, 3, 32, 32) → (B, 3072)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.classifier(x)

    def _prunable_layers(self):
        """Yields every PrunableLinear child module in the network."""
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                yield module

    def get_total_sparsity(self, threshold: float = 1e-2) -> float:
        """
        Network-wide sparsity: fraction of all gate elements below *threshold*,
        expressed as a percentage.
        """
        total_below = 0
        total_count = 0
        for layer in self._prunable_layers():
            gates = layer.get_gates()
            total_below += (gates < threshold).sum().item()
            total_count += gates.numel()
        return 100.0 * total_below / total_count if total_count > 0 else 0.0

    def get_all_gates(self) -> torch.Tensor:
        """Concatenated flat tensor of every gate value in the network."""
        return torch.cat(
            [layer.get_gates().view(-1) for layer in self._prunable_layers()]
        )
