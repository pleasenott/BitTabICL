# Research Proposal: BitTabICL — Stage-Aware Continual Quantization-Aware Training for Ultra-Low-Bit Tabular Foundation Models

**Date**: 2026-12-14  
**Backbone**: Open-source **TabICLv2** (`soda-inria/tabicl`, ~28M parameters: `27.55M` classifier / `28.54M` regressor)  
**Target Venues**: ICML / NeurIPS / ICLR / MLSys  
**Review Status**: Drafted via `research-refine` principles (local grounding + 2026 literature verification). External cross-model MCP reviewer not configured in current session (`REVIEW_UNAVAILABLE`); ready for `/research-review` or direct Pilot execution.

---

## 0. Problem Anchor (Immutable)

- **Bottom-line problem**: Make open-source Tabular Foundation Models (TabICLv2) accurately runnable at **ultra-low bit-widths (1.58-bit ternary `{-1,0,1}` / 2-bit weights, 8-bit or 4-bit activations)** while preserving both **point prediction accuracy** and **probabilistic calibration**, unlocking real memory/latency gains on commodity GPUs and edge CPUs.
- **Must-solve bottleneck**:
  1. Existing post-training weight quantization (*Memory Efficient TFMs*, Jul 2026) degrades noticeably at 2-bit (~90% baseline) and collapses to near-random at 1-bit, while ignoring activation quantization.
  2. Existing attention quantization (*Attention Quantization for TFMs*, `arXiv:2609.13031`, Sep 2026) stops at **FP8** (requires Hopper/Ada FP8 Tensor Cores) and leaves sub-8-bit weights/activations and edge CPU deployment unsolved.
  3. Zero published work investigates **Quantization-Aware Training (QAT)** or **1.58-bit / BitNet-style training** for Tabular Foundation Models.
- **Non-goals**:
  - NOT pretraining a Tabular Foundation Model from scratch (~24.5 H100 GPU-days is outside budget).
  - NOT adding bulky auxiliary adapters or multi-module wrappers that increase inference latency.
  - NOT claiming universal superiority over GBDTs on million-row streaming tasks where context length itself is the limit.
- **Constraints**:
  - Total GPU rental budget: **≤ ¥1,000 RMB** (~350–450 RTX 4090 GPU-hours).
  - Backbone must be fully open-source (`soda-inria/tabicl` checkpoints + synthetic prior generator).
  - Zero architectural bloat at inference time (strictly drop-in low-bit replacement).
- **Success condition**:
  - A **1.58-bit / 2-bit** TabICLv2 obtained via lightweight Continual QAT (≤5% of original pretraining compute, <¥500) recovers **≥98.5–99% of FP16 accuracy & calibration** across TabArena + BeyondArena (decisively beating PTQ and naive LLM-style QAT), and achieves measurable **end-to-end latency & memory speedup on real CPU / edge hardware**.

---

## 1. Grounding in TabICLv2 Architecture (Why Tabular QAT ≠ LLM QAT)

Unlike homogeneous decoder-only LLMs, **TabICLv2** (~28M params) is a **three-stage heterogeneous Transformer**:
1. **Stage 1 (`TF_col`, 3 blocks)**: Column-wise Set Transformer embedding continuous/categorical features via repeated feature grouping & target-aware embeddings.
2. **Stage 2 (`TF_row`, 3 blocks)**: Row-wise Interaction Transformer using `[CLS]` tokens + RoPE to compress each row into a fixed-dimensional vector.
3. **Stage 3 (`ICL`, 12 blocks)**: Dataset-wise In-Context Learning Transformer with **QASSMax** (Query-Aware Scalable Softmax), followed by a classification head or **999-quantile regression distribution head** (pinball loss).

Three tabular-specific failure mechanisms arise under naive low-bit quantization:
1. **Heterogeneous Stage Sensitivity**: `TF_col` entry projections process raw continuous physical values (high numerical sensitivity), whereas the 12-block `ICL` backbone & `TF_row` contain massive depthwise redundancy (*Effectively Shallow*, Oct 2026; *Is One Layer Enough?*, ICML 2026). Uniformly quantizing all blocks destroys numerical resolution early.
2. **Train–Test Activation Misalignment & QASSMax Drift**: In ICL forward passes, test rows attend to training rows (`test-train`) while training rows self-attend (`train-train`). Unaligned low-bit activation quantization scales between train and test rows cause severe prediction shifts (`arXiv:2609.13031`), and naive quantization disrupts QASSMax's sequence-length scaling MLP.
3. **Calibration & Distributional Collapse under Hard-Label QAT**: Training low-bit STE networks purely on noisy synthetic hard labels causes sharp degradation in probability calibration (ECE/LogLoss) and 999-quantile pinball tails, even when AUC partially recovers.

---

## 2. Proposed Method: `BitTabICL` (Minimal, Elegant, 0 Extra Inference Modules)

**One-sentence thesis**: By combining **stage-aware precision protection** with **posterior self-distillation** and **train-test shared-scale activation quantization** during short Continual QAT on TabICLv2's open synthetic data stream, a ~28M Tabular Foundation Model can be compressed to **1.58-bit ternary / 2-bit weights (W1.58A8 / W2A8 / W4A4)** at <5% of pretraining cost with near-lossless accuracy, preserved calibration, and real CPU/edge speedups.

### Exact Method Steps (What We Actually Build & Run)
1. **Continual QAT from Pretrained TabICLv2 Checkpoint** (no pretraining from scratch):
   - Initialize student $f_\theta^{\text{quant}}$ from the official FP16 TabICLv2 checkpoint (`jingang/TabICL`), and keep a frozen FP16 copy $f_{\theta_0}^{\text{FP16}}$ as teacher.
   - Sample synthetic tabular tasks online using TabICLv2's open synthetic SCM generator (same distribution family as Stage 1/2/3 pretraining).
2. **Heterogeneous Stage-Aware Quantization Scheme** (zero extra parameters):
   - **High-redundancy core (>90% of linear weights/FLOPs)**: Replace linear projections in `TF_row` (3 blocks) and `ICL` (12 blocks) — plus non-entry projections of `TF_col` — with **BitLinear** (`absmean` ternary 1.58-bit `{-1, 0, 1}` or 2-bit symmetric STE weights) + per-token / shared-scale **INT8 (or INT4) activations**.
   - **Precision-critical boundary (<5–8% of params)**: Keep the raw numerical input projection, QASSMax tiny scaling MLP, LayerNorms/RMSNorms, and final output head (especially 999-quantile regression head) in FP16/INT8. *(Exact boundary justified directly by Diagnostic Experiment Block 1.)*
3. **Train–Test Shared-Scale Activation Quantization (Aligned ICL-QAT)**:
   - Inside `ICL` blocks, compute activation quantization scales from the **in-context training rows** and reuse them for test rows during both QAT forward passes and inference, guaranteeing batch-size invariance and eliminating train-test quantization drift at sub-8-bit precision.
4. **Posterior Self-Distillation Loss (Preserving Calibration & Tails)**:
   - Train the quantized student with a combined objective:
     $$\mathcal{L}_{\text{QAT}} = (1 - \alpha)\,\mathcal{L}_{\text{task}}(y_{\text{syn}}, \hat{y}_S) + \alpha\,\mathcal{L}_{\text{distill}}\!\left(p_T(\cdot \mid \mathcal{D}_{\text{train}}, x_{\text{test}}),\; p_S(\cdot \mid \mathcal{D}_{\text{train}}, x_{\text{test}})\right)$$
     where $\mathcal{L}_{\text{distill}}$ is KL divergence on predictive class distributions (classification) or quantile/CDF distribution matching (regression), directly transferring the FP16 teacher's Bayesian posterior calibration.
5. **Optimizer Study (Muon-QAT vs AdamW-QAT)**:
   - TabICLv2 was pretrained with **Muon** (Newton-Schulz orthogonalized updates). We explicitly compare **Muon-QAT** vs **AdamW-QAT** under STE to test whether orthogonalized updates stabilize ternary weight transitions and suppress weight outliers.
6. **Real Low-Bit Deployment (On-Device AI Infra Closure)**:
   - Pack the trained 1.58-bit / 2-bit weights into real bit-packed representation (~5–7 MB) and benchmark end-to-end latency, peak RAM, and throughput on **CPU (ARM NEON / x86 AVX via LUT kernel / `T-MAC`-style packing)** and **consumer GPU (RTX 4090)** against FP16 TabICLv2, INT4 PTQ, and tuned LightGBM/CatBoost.

---

## 3. Simplicity & Anti-Bloat Check
- **New trainable components**: **0** (strictly modifies quantization wrappers & training loss on existing TabICLv2 weights).
- **Primary claim (C1)**: Stage-aware Continual QAT with posterior self-distillation & train-test scale alignment breaks the sub-4-bit collapse barrier of Tabular Foundation Models, enabling near-lossless **1.58-bit / 2-bit** TabICLv2 at <5% pretraining compute.
- **Supporting claim (C2)**: This ultra-low-bit TabICLv2 preserves **probabilistic calibration (ECE / LogLoss / Quantile Pinball)** and translates into **real end-to-end latency & memory reductions** on commodity CPUs/edge devices.
- **Rejected bloat**: No extra LoRA side-branches at inference, no complex learned per-layer bit-width search NAS, no dataset-specific fine-tuning required at test time.
