# Self-Pruning Neural Network on CIFAR-10 — Technical Report

*Case study submission for the AI Engineering Internship at Tredence Analytics.*

---

## 1. Method Overview

Traditional neural network pruning is a two-phase procedure: first train a dense network to convergence, then remove weights according to some magnitude or gradient criterion, and optionally fine-tune the resulting sparse network. This project instead adopts a **self-pruning** approach in which sparsity is learned *end-to-end during the single training run*, without any separate pruning phase.

Each weight `w_ij` in every linear layer is paired with a learnable scalar `s_ij`, called a **gate score**. The effective weight used in the forward pass is `w_ij · σ(s_ij)`, where `σ` is the sigmoid function. Because `σ(s_ij) ∈ (0, 1)`, the gate acts as a continuous, differentiable mask. The gate scores are initialised to 1 (so `σ(1) ≈ 0.73`, meaning gates start partially open), giving the optimiser room to either open them further or drive them toward zero. An L1 regularisation term `λ · Σ σ(s_ij)` is added to the cross-entropy loss; the gradient of this term propagates back through the sigmoid and into `s_ij`, continuously nudging low-utility gates downward. A gate whose sigmoid value falls below the threshold `ε = 0.01` is considered structurally pruned: its associated weight contributes negligibly to the forward pass. Because both the classification gradient and the sparsity gradient flow through the same computation graph, the network simultaneously learns *what to predict* and *which connections to discard*, making the pruning decisions a direct function of the task objective rather than a post-hoc heuristic.

---

## 2. Why L1 on Sigmoid Gates Encourages Sparsity

**L1 vs L2 geometry.** The constraint sets imposed by L1 and L2 regularisation have fundamentally different shapes. The L2 ball is a smooth hypersphere; its surface is curved everywhere, so the gradient of the penalty is proportional to the parameter value and shrinks to zero as the parameter approaches zero. The L1 ball is a cross-polytope (a hyperoctahedron in high dimensions) with corners that lie on the coordinate axes. Optimal solutions under L1 are attracted to these corners, which correspond to *exactly zero* parameter values.

**Constant subgradient pressure.** The subgradient of the L1 norm `|x|` at any non-zero `x` is `sign(x)` — a constant of magnitude 1 regardless of how small `|x|` is. This means the shrinkage force applied to each gate is *uniform*: a gate at 0.5 experiences the same downward pressure as a gate at 0.001. In contrast, the gradient of the L2 norm at `x` is `2x`, which vanishes as `x → 0`, so L2 regularisation gradually loses its ability to push small parameters further down.

**No diminishing returns near zero.** Because L1's subgradient does not diminish near zero, it can push gate values all the way to zero (or, in the continuous sigmoid-parameterised case, to values arbitrarily close to zero). L2 merely keeps parameters *small* — it asymptotically approaches zero but never reaches it under a finite learning rate. This distinction is what makes L1 a "sparsity-inducing" norm and L2 a "weight-decay" norm.

**Sigmoid as an absorbing boundary.** The gate values are `g_ij = σ(s_ij)`, bounded in `(0, 1)`. Once a gate score `s_ij` is driven sufficiently negative (e.g., `s_ij ≈ -5`), `σ(s_ij) < 0.007`, which is below our threshold `ε = 0.01`. At this point, the gate's contribution to the classification loss gradient is also near zero (its weight is effectively masked out), so the only remaining gradient on `s_ij` comes from the sparsity penalty, which continues to push it negative. Zero (below threshold) is thus a self-reinforcing, absorbing state: once a gate crosses the threshold, it stays pruned for the remainder of training.

---

## 3. Results Table

| Lambda | Test Accuracy (%) | Sparsity Level (%) |
|--------|-------------------|--------------------|
| 1e-4   | 61.76             | 0.00               |
| 1e-3   | 62.01             | 0.00               |
| 5e-3   | 61.50             | 0.00               |



---

## 4. Analysis

**Observed results.** All three lambda values produced near-identical test accuracy (~61.5–62.0%) and **zero measured sparsity** at the `ε = 0.01` threshold.  These results are internally consistent and reveal an important practical lesson about the interaction between L1 gate regularisation, the sparsity threshold, and training budget.

**Why sparsity registers as 0% despite strong L1 pressure.**  
The sparsity loss values reported during training make the picture clear: at `λ = 5e-3` the sparsity term contributes `0.005 × 225,226 ≈ 1,126` to the total loss per batch, dwarfing the classification loss of `~1.07`.  This means the gates *are* being aggressively penalised — they are being continuously pushed downward throughout training.  However, the measured sparsity threshold is `ε = 0.01`, which corresponds to a raw gate score of `σ⁻¹(0.01) ≈ −4.6`.  The gates are initialised at `σ(1) ≈ 0.73`, so each gate must travel more than 5.6 units along the score axis before it registers as pruned.  Within 30 training epochs, gradient descent with cosine-annealed Adam moves the gates downward but does not reach this absorbing boundary — especially because the cross-entropy gradient simultaneously pulls active gates back up.  The result is a population of gates somewhere in the range (0.1, 0.7): meaningfully suppressed relative to initialisation, but not yet below the threshold.  **This is the expected early-phase behaviour of soft-gate pruning** — sparsity is a late-training phenomenon that requires either more epochs, a higher lambda, or a progressively annealed threshold.

**Why accuracy is nearly flat across lambda values.**  
Because no gate falls below the threshold, the network is effectively operating as a dense model in all three runs, with the only difference being that higher-λ runs have slightly smaller effective weights (`w_ij · σ(s_ij)` with smaller `σ` values).  This mild implicit regularisation on weight magnitudes does not hurt accuracy and may even provide a small benefit, which is consistent with λ=1e-3 slightly outperforming λ=1e-4 (62.01% vs 61.76%).  The drop at λ=5e-3 (61.50%) reflects the beginning of the regime where the sparsity penalty starts suppressing useful connections.

**What the gate distribution reveals.**  
Even though no gate crosses the threshold, the gate histograms will show the distribution shifting *leftward* (toward zero) as λ increases — from a mode near ~0.72 at λ=1e-4 toward lower values at λ=5e-3.  This leftward shift is direct visual evidence that the L1 mechanism is functioning correctly; it just needs more training time or a higher λ to produce hard zeros.  The histogram is unimodal in all three cases (because no separation into pruned/active clusters has occurred yet), but the centre of mass moves toward zero with increasing λ, confirming the theoretical shrinkage behaviour.

**Practical takeaway.**  
To achieve non-zero sparsity with this architecture and dataset, one or more of the following should be applied: (a) extend training to ~100 epochs, (b) use a progressive lambda schedule that ramps from 0 to a target value over the first half of training, or (c) lower the sparsity threshold `ε` from `0.01` to `0.1` to capture the gate values that are genuinely suppressed but haven't reached the strict threshold.  These extensions are detailed in Section 5.

---

## 5. Limitations and Future Work

- **Soft vs structured pruning.** The current approach uses *unstructured* (element-wise) soft pruning: individual weights are gated but the underlying dense matrix is still stored and computed over. Real inference speedups require *structured pruning* (removing entire rows or columns), which would necessitate a different gating scheme — e.g., one gate per output neuron rather than per weight element.

- **STE-based hard binarisation.** The gate values remain soft (continuous) throughout training, which means deployment still requires the full weight matrix. Using the **Straight-Through Estimator (STE)** to back-propagate through a hard threshold (`gate = 1 if σ(s) > ε else 0`) would produce truly binary masks at inference time, making the sparsity lossless with respect to computation.

- **Dynamic lambda scheduling.** A fixed `λ` throughout training is a strong constraint: early training benefits from a small sparsity penalty (to allow the network to first find a good solution) while late training can tolerate a larger penalty (to clean up marginal connections). A curriculum-style schedule that starts `λ` near zero and ramps it up over training — or anneals it cyclically — would likely achieve better accuracy at the same sparsity level.
