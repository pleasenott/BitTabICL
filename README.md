# BitTabICL & BitTabICL-Turbo

**Breaking the Parameter–Compute Dual Asymmetry in Tabular Foundation Models via Stage-Aware Continual QAT, Posterior Self-Distillation, and Real 2-Bit-Packed AVX2 LUT Inference.**

> Official experimental codebase, real C++ AVX2 multiply-free LUT engine, and verified benchmark results built on top of open-source **TabICLv2** (`soda-inria/tabicl`, ~28M parameters).

---

## Key Discoveries & Highlights

1. **Parameter–Compute Dual Asymmetry in Three-Stage TFMs (TabICLv2)**
   - **Parameter Wall (91.3% of weights)** lives in **Stage 3 (`ICL_CORE`, 12 blocks, $d=512$)** — ideal for **1.58-bit ternary (`{-1, 0, +1}`) + INT8 activation (`W1.58A8`)** compression.
   - **Compute Wall (62%–78% of CPU runtime on wide tables)** lives in **Stages 1–2 (`col_embedder + row_interactor`, only 4.6% of weights)** — caused by `feature_group="same"` (3× redundant circular feature tokens), `128` inducing points, and `3+3` blocks.
2. **Naive LLM-Style QAT & 4-bit Regression PTQ Both Collapse**
   - Uniform LLM-style 1.58-bit QAT (`ALL 99.5%`) completely fails to converge on TabICLv2 (`Acc = 37.9%` flat after 400 steps).
   - On TabICLv2's **999-quantile Regressor**, naive uniform **4-bit PTQ** catastrophically collapses (`NRMSE: 0.305 → 0.911`), caused by the tiny numerical boundary (`col_embedder` + `999-quantile decoder`, ~8% of params).
   - Calibration (`LogLoss` / `ECE`) collapses far earlier than `ROC-AUC` under PTQ (e.g., `ECE` jumps 7× at W3 even when `AUC` drops only `-0.0078`).
3. **BitTabICL & BitTabICL-Turbo (Trained in <20 min on 1× RTX 2080 Ti)**
   - **Stage-Aware Continual QAT + Posterior Self-Distillation** (KL divergence for classification; **1-Wasserstein** alignment across all 999 quantiles for regression) + **Stage-Bridge Row-Representation Alignment** + **Train–Test Shared-Scale INT8 Activation Quantization** + **Muon-QAT** (outperforming AdamW-QAT by `-34% ECE`).
   - **Real 2-Bit-Packed C++ AVX2 `vpshufb` Multiply-Free LUT Kernel** (`bitlinear_avx2.cpp`): bit-exact (`rel_err = 2.55e-7`), **9.55 MB** packed total model (**11.5× smaller than FP32**), **`2.68×`** layer-level and **`3.14×`** end-to-end pure CPU speedup.

---

## Main Results

### 1. Official TabArena Benchmark (30 Real-World Classification Datasets)

| Method | Packed Size | Real CPU Speedup (`N=256 / 1024 / 2048`) | AUC ↑ | Acc ↑ | LogLoss ↓ | ECE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| FP16 TabICLv2 (Upper Bound) | 55.1 MB (110.2 MB FP32) | `1.00× / 1.00× / 1.00×` | **0.8608** | **0.8712** | **0.3039** | **0.0258** |
| **BitTabICL `W1.58A8` (Ours)** | **11.15 MB (9.9×)** | `1.15× / 1.04× / 1.06×` | **0.8475** | **0.8585** | **0.3340** | **0.0301** |
| **BitTabICL-Turbo-Fast (Ours)** | **9.99 MB (11.0×)** | **`1.53× / 1.92× / 2.30×`** | **0.8406** | **0.8501** | **0.3494** | **0.0274** |
| **BitTabICL-Turbo-Ultra (Ours)** | **9.55 MB (11.5×)** | **`1.79× / 2.15× / 3.14×`** | **0.8407** | **0.8485** | **0.3507** | **0.0260** |
| CatBoost | — | — | 0.8411 | 0.8534 | 0.3498 | 0.0413 |
| LightGBM | — | — | 0.8340 | 0.8505 | 0.4524 | 0.0756 |
| PTQ_ICL_W1.58 (Stage-Aware PTQ, no QAT) | 11.15 MB | — | 0.8212 | 0.8047 | 0.6694 | 0.2533 |
| PTQ_ALL_W4 (Uniform 4-bit PTQ) | ~14 MB | `1.00×` | 0.8123 | 0.8148 | 0.4273 | 0.0669 |
| PTQ_ALL_W1.58 (Uniform 1.58-bit PTQ) | ~7 MB | — | 0.7214 | 0.6642 | 0.8095 | 0.2082 |

- `BitTabICL W1.58A8` beats **LightGBM on 70.0%** and **CatBoost on 63.3%** of the 30 official TabArena datasets, with **0.0000 AUC / LogLoss drop** moving from `W1.58A16` to Train–Test Shared-Scale `W1.58A8`.
- `BitTabICL-Turbo-Ultra` compresses TabICLv2 to **9.55 MB (11.5×)** and achieves **`3.14×` real end-to-end CPU speedup** while matching FP16 calibration (`ECE 0.0260 vs 0.0258`), tying CatBoost, and beating LightGBM & 4-bit PTQ.

### 2. Core Ablation Ladder (M2 Pilot, 400 Steps, `W1.58A8`)

| Method | AUC ↑ | Acc ↑ | LogLoss ↓ | ECE ↓ |
| :--- | :---: | :---: | :---: | :---: |
| FP16 Teacher | 0.9909 | 0.9559 | 0.1330 | 0.0205 |
| Naive Uniform LLM-style QAT (`ALL`, Hard CE, AdamW) | 0.6830 | 0.3789 | 1.2395 | 0.1318 |
| + Stage-Aware Boundary Protection (`ICL_CORE`, Hard CE, AdamW) | 0.9483 | 0.8488 | 0.4906 | 0.1556 |
| + Posterior KL Self-Distillation (AdamW) | 0.9704 | 0.8925 | 0.3292 | 0.0967 |
| **+ Muon-QAT (Ours)** | **0.9716** | **0.8950** | **0.2992** | **0.0636** |

### 3. TabICLv2 999-Quantile Regressor (`W1.58A8`, 800 Steps)

| Method | NRMSE ↓ | 999-Quantile NPinball ↓ |
| :--- | :---: | :---: |
| FP16 Teacher | 0.3077 | 0.0845 |
| Naive Uniform W4 PTQ | 0.9107 | — |
| Stage-Aware W1.58A8 PTQ | 0.7066 | 0.3350 |
| Hard Pinball QAT (Muon) | 0.3479 | 0.0936 |
| **BitTabICL-Reg (1-Wasserstein 999-Quantile Self-Distillation + Muon)** | **0.3209** | **0.0875** |

---

## Repository Structure

```text
.
├── experiments/
│   ├── m1_ptq_diagnostic.py           # M1: Stage-wise & per-block PTQ sensitivity + calibration collapse
│   ├── m2_qat_pilot.py                # M2: 4-arm Continual QAT ablation (Naive vs StageAware vs KL vs Muon)
│   ├── track_a_scale_qat.py           # Track A: Scaled Classifier (1600 steps) & 999-Quantile Regressor QAT
│   ├── track_b_tabarena_eval.py       # Track B: 30-dataset Official TabArena offline benchmark evaluation
│   ├── track_d_bittabicl_turbo.py     # Track D: Dual-Asymmetry Joint Compression (BitTabICL-Turbo Fast/Ultra)
│   ├── download_benchmarks.py         # Optional OpenML/BeyondArena benchmark downloader
│   ├── export_packed_checkpoints.py   # Pack trained checkpoints into real ~9.5-13 MB 2-bit-packed artifacts
│   ├── track_c_edge_kernel/
│   │   ├── bitlinear_avx2.cpp         # Zero-multiplication 2-bit-packed AVX2 vpshufb LUT C++ kernel
│   │   ├── benchmark_cpu_edge.py      # Bit-exactness unit test, real memory footprint & layer CPU speed
│   │   └── end2end_packed_tabicl.py   # End-to-end packed BitTabICL CPU inference engine
│   └── results/                       # Verified JSON logs for M1, M2, Track A, B, C, D
├── refine-logs/
│   ├── FINAL_PROPOSAL.md              # Problem-anchored method proposal
│   └── EXPERIMENT_PLAN.md             # Claim-driven experiment roadmap
└── idea-stage/
    └── TABULAR_2026_LIT_AND_IDEAS.md  # 2026 Tabular Foundation Model literature landscape
```

---

## Quick Start & Reproduction

### 1. Environment Setup
```bash
conda create -n bittabicl python=3.11 -y
conda activate bittabicl
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
git clone https://github.com/soda-inria/tabicl.git
pip install -e ./tabicl
pip install -r requirements.txt
```

### 2. Build the C++ AVX2 2-Bit-Packed Ternary LUT Kernel
```bash
g++ -O3 -mavx2 -mfma -fopenmp -shared -fPIC \
    experiments/track_c_edge_kernel/bitlinear_avx2.cpp \
    -o experiments/track_c_edge_kernel/libbitlinear_avx2.so
```

### 3. Run Experiments
```bash
# M1: Stage-wise & per-block PTQ sensitivity diagnostic
python experiments/m1_ptq_diagnostic.py

# M2: 4-arm Continual QAT ablation pilot (W1.58A8)
python experiments/m2_qat_pilot.py --steps 400

# Track A: Scaled Classifier & 999-Quantile Regressor QAT
python experiments/track_a_scale_qat.py --cls_steps 1600 --reg_steps 800

# Track B: Evaluate across 30 Official TabArena datasets
python experiments/track_b_tabarena_eval.py

# Track C: Verify AVX2 LUT kernel exactness & benchmark CPU latency
python experiments/track_c_edge_kernel/benchmark_cpu_edge.py
python experiments/track_c_edge_kernel/end2end_packed_tabicl.py

# Track D: Dual-Asymmetry Joint Compression (BitTabICL-Turbo Fast & Ultra)
python experiments/track_d_bittabicl_turbo.py --steps 1400
```
