# Experiment Plan: BitTabICL (Continual QAT for Ultra-Low-Bit TabICLv2)

**Problem**: Sub-4-bit (1.58-bit / 2-bit) quantization collapses Tabular Foundation Models under PTQ, while FP8 attention quantization requires specialized Hopper/Ada Tensor Cores and leaves edge/CPU inference unresolved.  
**Method Thesis**: Stage-aware Continual QAT with posterior self-distillation and train-test shared-scale activation quantization recovers near-FP16 accuracy and calibration in 1.58-bit/2-bit TabICLv2 at <5% pretraining cost, enabling real LUT/INT edge speedups.  
**Date**: 2026-12-14  
**Hard Budget Cap**: **≤ ¥1,000 RMB** (~350–450 RTX 4090 GPU-hours)

---

## 1. Claim Map

| Claim | Why It Matters | Minimum Convincing Evidence | Linked Blocks |
| :--- | :--- | :--- | :--- |
| **C1 (Primary)** | Sub-4-bit (W1.58A8 / W2A8) TabICLv2 via short Continual QAT breaks the 2-bit/1-bit PTQ collapse barrier and matches FP16 performance across diverse benchmarks | On TabArena + BeyondArena (classification & regression), BitTabICL recovers ≥98.5% of FP16 AUC/RMSE, beats PTQ (AWQ/GPTQ/RTN) by large margins at 1.58–2 bits, and outperforms Naive LLM-style QAT | B1, B2, B3 |
| **C2 (Supporting)** | Tabular-specific QAT design (stage-aware protection + posterior self-distillation + train-test scale alignment) uniquely preserves **probabilistic calibration** and delivers **real edge CPU/GPU speedups** | Calibration metrics (ECE, LogLoss, 999-quantile Pinball Loss) stay within tight delta of FP16 (where PTQ & hard-label QAT degrade); real packed LUT/INT kernel shows ≥2.5×–4× CPU speedup & ~75–85% weight memory drop vs FP16 | B1, B3, B4, B5 |

**Anti-claims explicitly ruled out**:
1. *"Any generic LLM QAT / BitNet script works equally well out of the box."* → Ruled out in **B3** (vs Uniform Naive QAT & Hard-Label QAT & Unaligned Activation Quant).
2. *"Gain comes only from extra training steps on synthetic data, not QAT."* → Ruled out in **B2/B3** (FP16 continual training control with same synthetic steps).
3. *"Only AUC survives; probabilities and regression quantiles are silently broken."* → Ruled out by reporting **ECE, LogLoss, Brier, Pinball Loss** in every table.

---

## 2. Paper Storyline

- **Main paper must prove**:
  - **B1**: Diagnostic — 3-stage heterogeneous quantization sensitivity & calibration collapse of PTQ on TabICLv2 (`TF_col` vs `TF_row` vs `ICL`).
  - **B2**: Main Benchmark — Full TabArena + BeyondArena comparison (FP16 TabICLv2, INT4/2-bit/1.58-bit PTQ, BitTabICL W1.58A8 / W2A8 / W4A4, LightGBM, CatBoost).
  - **B3**: Novelty & Simplicity Ablations — Isolate (i) Stage-aware boundary protection, (ii) Posterior self-distillation vs hard labels, (iii) Train-test shared-scale alignment, (iv) **Muon-QAT vs AdamW-QAT**, and (v) Compute scaling curve (1k / 5k / 20k QAT steps).
  - **B4**: Real Edge / Commodity Hardware Deployment — Packed 1.58-bit/2-bit LUT CPU inference (Mac Apple Silicon / x86 AVX / ARM) + RTX 4090 memory & latency vs FP16 TabICLv2 and GBDTs.
- **Appendix can support**:
  - **B5**: Failure & Robustness Analysis — Per-dataset breakdown on BeyondArena (high-dim, grouped, temporal, heavy-tail regression) + long-context (10k–100k rows) QASSMax scaling stability under quantization.
- **Experiments intentionally cut**:
  - From-scratch 1.58-bit pretraining for 24.5 H100-days (prohibitive budget, unnecessary for C1).
  - Custom mobile NPU proprietary SDK compilation (reproducible CPU/Apple Silicon/RTX 4090 benchmarks are cleaner and verifiable).

---

## 3. Detailed Experiment Blocks

### Block 1: Three-Stage Heterogeneous Sensitivity & Calibration Diagnosis (MUST-RUN)
- **Claim tested**: Motivates C1 & C2 (proves *why* uniform sub-4-bit PTQ fails on TabICLv2).
- **Datasets**: 10 representative TabArena datasets (5 classification + 5 regression, varying row/col sizes).
- **Compared systems**: FP16 TabICLv2 vs RTN / AWQ / GPTQ at W4 / W2 / W1.58, applied selectively to: (a) `TF_col` only, (b) `TF_row` only, (c) `ICL` only, (d) `QASSMax`/Head only, (e) Full model.
- **Metrics**: Primary: ROC-AUC (cls), RMSE/R² (reg); Secondary: LogLoss, ECE, Quantile Pinball Loss.
- **Success criterion**: Clear separation in sensitivity across stages (confirming numerical entry/head sensitivity vs `ICL`/`TF_row` compressibility) and measurable calibration degradation before AUC collapses.
- **Target**: Figure 1 (Stage-by-stage sensitivity heatmap + calibration degradation curve).

### Block 2: Main Benchmark Evaluation on TabArena & BeyondArena (MUST-RUN)
- **Claim tested**: C1 & C2.
- **Datasets**: Full **TabArena** suite (classification + regression) + **BeyondArena** representative non-I.I.D. / high-dim subsets (`TabArena/BeyondArena`).
- **Compared systems**:
  1. Upper bound: FP16 TabICLv2 (+ FP16 continual control)
  2. PTQ Baselines: RTN / GPTQ / AWQ at INT4, INT2, 1.58-bit
  3. Classical Edge Baselines: Tuned LightGBM, CatBoost
  4. **Ours (BitTabICL)**: W1.58A8 (Ternary), W2A8, W4A4
- **Metrics**: Elo / Mean Rank, Normalized ROC-AUC, LogLoss, ECE, RMSE, Pinball Loss, Model Size (MB).
- **Setup**: 3 seeds for QAT checkpoint (or 1 full run + 3 seeds on core ablations if budget tight); standard TabArena/BeyondArena official outer CV splits.
- **Success criterion**: BitTabICL-W1.58A8 / W2A8 achieves ≥98.5% of FP16 normalized score, beats 2-bit/1.58-bit PTQ by ≥5–15% relative, and stays competitive with/beats LightGBM/CatBoost on I.I.D. regimes while shrinking weights ~6–10×.
- **Target**: Table 1 (Main TabArena & BeyondArena results) + Figure 2 (Accuracy–Memory–Calibration Pareto Frontier).

### Block 3: Mechanism Isolation & Muon-vs-AdamW QAT Ablations (MUST-RUN)
- **Claim tested**: C1 (novelty isolation + simplicity check).
- **Datasets**: 15-dataset dev benchmark (10 cls + 5 reg from TabArena/BeyondArena).
- **Ablation matrix**:
  1. Full BitTabICL (W1.58A8)
  2. `w/o Stage-Aware Protection` (uniform 1.58-bit across all layers including `TF_col` entry & head)
  3. `w/o Posterior Self-Distillation` (hard synthetic ground-truth loss only)
  4. `w/o Train-Test Shared-Scale Activation Quant` (independent test-batch dynamic scaling)
  5. `AdamW-QAT` vs `Muon-QAT` (same step budget & tuned LR)
  6. Step-budget curve: 1k / 3k / 10k / 30k QAT steps
- **Metrics**: ΔROC-AUC, ΔLogLoss, ΔECE, ΔPinball Loss, training loss stability.
- **Target**: Table 2 (Ablation table) + Figure 3 (QAT step-scaling & Muon vs AdamW convergence).

### Block 4: Real Low-Bit Edge/CPU & Commodity GPU Benchmarking (MUST-RUN)
- **Claim tested**: C2 (real hardware speedup, not just simulated fake-quant!).
- **Hardware**: (a) Laptop CPU (Apple Silicon M-series or x86 AVX-512/AVX2), (b) Single RTX 4090 GPU.
- **Systems**: FP16 TabICLv2 (PyTorch), INT4 PTQ (if unpacked/packed), **BitTabICL W1.58A8** (real bit-packed LUT kernel e.g. `T-MAC` / C++ NEON/AVX / Triton kernel), LightGBM / CatBoost (CPU).
- **Metrics**: End-to-end latency (ms) across context sizes $N \in \{500, 2000, 10000, 50000\}$, peak RAM/VRAM (MB), throughput (rows/sec), model disk footprint (MB).
- **Success criterion**: ≥2.5×–4× real CPU latency speedup over FP16 TabICLv2 and ≥75% weight footprint reduction (~5–7 MB), with verified bit-exact match to simulated QAT accuracy.
- **Target**: Table 3 + Figure 4 (Latency vs Context Size scaling on CPU & GPU).

### Block 5: Long-Context Extrapolation & Failure Mode Diagnosis (NICE-TO-HAVE / APPENDIX)
- **Claim tested**: Robustness under extreme context scaling (10k → 100k rows) and non-I.I.D. BeyondArena slices.
- **Focus**: Does 1.58-bit/2-bit QAT preserve TabICLv2's QASSMax long-context extrapolation, and where do residual errors concentrate (e.g., extreme high-cardinality or sharp threshold tables)?

---

## 4. Execution Order & Budget-Controlled Milestones (Total ≤ ¥1,000)

| Milestone | Stage | Hardware & Time | Est. Cost | Go / No-Go Decision Gate |
| :--- | :--- | :--- | :--- | :--- |
| **M0** | **Repo & Environment Sanity**: Clone `soda-inria/tabicl`, inspect `ColEmbedding` / `RowInteraction` / `ICL` exact layer names & param counts, verify synthetic data generator & 1 TabArena dataset eval | Local CPU/laptop (2–3 hrs) | **¥0** | Official FP16 TabICLv2 inference + synthetic data generator run cleanly with zero errors |
| **M1** | **Block 1 PTQ Diagnostic**: Run selective stage-wise PTQ (W4 / W2 / W1.58) on 10 TabArena datasets (5 cls + 5 reg) | 1× RTX 4090 (2–3 hrs) | **¥6–10** | Confirm (a) sub-4-bit PTQ drops sharply, (b) clear heterogeneous stage sensitivity across `TF_col` / `TF_row` / `ICL` |
| **M2** | **¥20 Core Go/No-Go Pilot**: Run 3,000–5,000 steps of Continual QAT (`W1.58A8` + `W2A8`) comparing Naive QAT vs BitTabICL (distill + stage-aware + shared-scale) + Muon vs AdamW; eval on the 10 datasets | 1× RTX 4090 (8–12 hrs) | **¥20–35** | **GO**: W1.58A8 recovers ≥97% FP16 score (or W2A8 ≥99%) and decisively beats PTQ & Naive QAT. **PIVOT**: If W1.58A8 plateaus <94% while W2A8/W4A4 hits 99.5%, shift primary bit-width focus to W2A8/W4A4 + W1.58A8 analysis |
| **M3** | **Full QAT Training & Block 3 Ablations**: Train full BitTabICL checkpoints (classifier + regressor, 15k–30k steps) + run all Block 3 ablations | 1× RTX 4090 (60–100 hrs) or 1× A100 (25–40 hrs) | **¥200–350** | Full BitTabICL hits target ≥98.5–99% FP16 accuracy & calibration; every ablation cleanly isolates its component |
| **M4** | **Block 2 Full Benchmark**: Evaluate across full TabArena + BeyondArena subsets + GBDT baselines | 1× RTX 4090 (30–50 hrs) | **¥80–150** | Main tables & Pareto plots complete; statistically significant wins over PTQ |
| **M5** | **Block 4 Real Edge/CPU Kernel & Polish**: Implement real packed 1.58-bit/2-bit LUT/C++/Triton inference benchmark + Block 5 robustness + figures | Local CPU/Mac + 1× 4090 (15 hrs) | **¥40–80** | Verified real speedup ≥2.5× on CPU, bit-exact accuracy verified |
| **TOTAL** | **Complete Paper + Rebuttal Buffer** | — | **¥350–625** | Leaves **¥375–650** safety buffer inside the ¥1,000 budget! |
