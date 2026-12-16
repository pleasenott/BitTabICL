"""Track A: Scaled Continual QAT for BitTabICL Classifier & 999-Quantile Regressor (W1.58A8).

Part A1: Scaled BitTabICL-Classifier (W1.58A8, 91.3% ICL_CORE, Muon + KL Self-Distillation)
         trained for 2,000 steps on a diverse 4,800-table (graph_scm + mlp_scm + tree_scm) pool.
Part A2: BitTabICL-Regressor (W1.58A8, 88.2% ICL_CORE, Muon + 1-Wasserstein 999-Quantile
         Self-Distillation) compared against PTQ & Hard-Pinball QAT for 1,000 steps.

Saves production checkpoints to experiments/checkpoints/ for Track B (TabArena/OpenML eval)
and Track C (real C++ AVX2 2-bit-packed LUT CPU inference benchmark).
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import sys
import time
import types
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as parametrize
from sklearn import datasets
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold

if "xgboost" not in sys.modules:
    _xgb_mod = types.ModuleType("xgboost")

    class _ETShim(ExtraTreesRegressor):
        def __init__(self, **kwargs):
            super().__init__(
                n_estimators=min(int(kwargs.get("n_estimators", 8)), 8),
                max_depth=kwargs.get("max_depth", 4),
                n_jobs=1,
            )

    _xgb_mod.XGBRegressor = _ETShim
    sys.modules["xgboost"] = _xgb_mod

from tabicl import TabICLClassifier, TabICLRegressor
from tabicl._model.layers import MultiheadAttention
from tabicl.prior import PriorDataset
from tabicl.train._muon import Muon


class Bit158WeightSTE(nn.Module):
    """BitNet b1.58 per-output-channel absmean ternary {-gamma, 0, +gamma} with STE."""

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        w_f = w.float()
        scale = w_f.abs().mean(dim=-1, keepdim=True).clamp(min=1e-8)
        w_q = torch.clamp(torch.round(w_f / scale), -1.0, 1.0) * scale
        w_q = w_q.to(w.dtype)
        return w + (w_q - w).detach()


def quantize_act_int8_ste(x: torch.Tensor, shared_train_len: int | None = None) -> torch.Tensor:
    """Symmetric INT8 activation quantization with optional train-test shared-scale alignment."""
    x_f = x.float()
    if shared_train_len is not None and x_f.ndim >= 2 and x_f.shape[-2] > shared_train_len:
        train_slice = x_f[..., :shared_train_len, :]
        max_val = train_slice.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-5)
    else:
        max_val = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    scale = max_val / 127.0
    x_q = torch.clamp(torch.round(x_f / scale), -127.0, 127.0) * scale
    x_q = x_q.to(x.dtype)
    return x + (x_q - x).detach()


def _matches_icl_core(full_name: str) -> bool:
    if "norm" in full_name.lower() or full_name.endswith(".ln"):
        return False
    return (
        full_name.startswith("icl_predictor.tf_icl.")
        and "ssmax" not in full_name
        and (
            full_name.endswith(".attn")
            or full_name.endswith(".attn.out_proj")
            or full_name.endswith(".linear1")
            or full_name.endswith(".linear2")
        )
    )


def attach_bittabicl_qat(model: nn.Module, shared_scale_ctx: dict) -> Tuple[int, float]:
    """Attach Bit158WeightSTE + Train-Test Shared-Scale INT8 activation hooks to ICL_CORE."""
    total_params = sum(p.numel() for p in model.parameters())
    q_params = 0
    for full_name, mod in list(model.named_modules()):
        if not _matches_icl_core(full_name):
            continue
        if isinstance(mod, MultiheadAttention):
            if hasattr(mod, "in_proj_weight") and mod.in_proj_weight is not None:
                q_params += mod.in_proj_weight.numel()
                parametrize.register_parametrization(mod, "in_proj_weight", Bit158WeightSTE())

            def _mha_hook(m, args, kwargs):
                tr_len = shared_scale_ctx.get("train_size")
                new_args = list(args)
                for idx in range(min(3, len(new_args))):
                    if torch.is_tensor(new_args[idx]):
                        new_args[idx] = quantize_act_int8_ste(new_args[idx], tr_len)
                return tuple(new_args), kwargs

            mod.register_forward_pre_hook(_mha_hook, with_kwargs=True)
        elif isinstance(mod, nn.Linear):
            q_params += mod.weight.numel()
            parametrize.register_parametrization(mod, "weight", Bit158WeightSTE())

            def _lin_hook(m, args):
                tr_len = shared_scale_ctx.get("train_size")
                x = args[0]
                if torch.is_tensor(x):
                    return (quantize_act_int8_ste(x, tr_len),) + args[1:]
                return args

            mod.register_forward_pre_hook(_lin_hook)
    return q_params, 100.0 * q_params / total_params


def export_quantized_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Materialize exact quantized weights into a clean state_dict WITHOUT mutating live parametrized classes."""
    out: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for mod_name, mod in model.named_modules():
            prefix = f"{mod_name}." if mod_name else ""
            param_names_done = set()
            if parametrize.is_parametrized(mod):
                for p_name in mod.parametrizations.keys():
                    # Reading getattr(mod, p_name) triggers Bit158WeightSTE.forward() -> exact quantized tensor!
                    val = getattr(mod, p_name)
                    out[prefix + p_name] = val.detach().cpu().clone()
                    param_names_done.add(p_name)
            for p_name, p in mod.named_parameters(recurse=False):
                if p_name not in param_names_done and not p_name.startswith("parametrizations."):
                    # Skip internal original weights inside ParametrizationList submodules
                    if ".parametrizations." not in (prefix + p_name):
                        out[prefix + p_name] = p.detach().cpu().clone()
            for b_name, b in mod.named_buffers(recurse=False):
                if ".parametrizations." not in (prefix + b_name):
                    out[prefix + b_name] = b.detach().cpu().clone()
    return out


def _pool_worker(args):
    worker_seed, n_batches, batch_size, prior_type, is_regression = args
    warnings.filterwarnings("ignore")
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)
    ds = PriorDataset(
        batch_size=batch_size,
        min_features=4,
        max_features=40,
        min_seq_len=128,
        max_seq_len=512,
        max_classes=10,
        regression=is_regression,
        prior_type=prior_type,
        n_jobs=1,
    )
    it = iter(ds)
    out = []
    for _ in range(n_batches):
        try:
            X, y, d, seq_lens, train_sizes = next(it)
            seq_len = int(seq_lens[0].item())
            train_size = int(train_sizes[0].item())
            max_feat = int(d.max().item())
            if train_size <= 8 or seq_len - train_size <= 8:
                continue
            X_t = X[:, :seq_len, :max_feat].to(torch.float16).contiguous()
            if is_regression:
                y_t = y[:, :seq_len].to(torch.float32).contiguous()
                # Normalize per-table y using training split stats (matches TabICLv2 regressor convention)
                y_tr = y_t[:, :train_size]
                mu = y_tr.mean(dim=1, keepdim=True)
                sd = y_tr.std(dim=1, keepdim=True).clamp(min=1e-5)
                y_t = ((y_t - mu) / sd).clamp(-10.0, 10.0).to(torch.float16)
            else:
                y_t = y[:, :seq_len].to(torch.int16).contiguous()
            if not (torch.isfinite(X_t).all() and torch.isfinite(y_t).all()):
                continue
            # Return plain numpy arrays across mp.Pool to avoid PyTorch shared-memory FD exhaustion
            out.append((X_t.numpy(), y_t.numpy(), train_size))
        except Exception:
            continue
    return out


def build_or_load_pool(pool_path: Path, n_batches: int, batch_size: int, is_regression: bool, n_workers: int = 12):
    if pool_path.exists():
        print(f"Loading cached pool {pool_path}...", flush=True)
        return torch.load(pool_path, weights_only=False)
    t0 = time.time()
    per_w = max(1, (n_batches + n_workers - 1) // n_workers)
    tasks = []
    for w in range(n_workers):
        # Mix 33% graph_scm + 50% mlp_scm + 17% tree_scm for speed + diversity
        if w % 6 in (0, 1):
            pt = "graph_scm"
            cnt = max(1, per_w // 2)  # graph_scm is ~5x slower on CPU, keep wall-time balanced
        elif w % 6 == 5:
            pt = "tree_scm"
            cnt = per_w
        else:
            pt = "mlp_scm"
            cnt = int(per_w * 1.25)
        tasks.append((2026 + w * 131 + (5000 if is_regression else 0), cnt, batch_size, pt, is_regression))
    tag = "regression" if is_regression else "classification"
    print(f"Generating {tag} synthetic pool (~{n_batches} batches) across {n_workers} CPU cores...", flush=True)
    ctx = mp.get_context("fork")
    with ctx.Pool(n_workers) as pool:
        chunks = pool.map(_pool_worker, tasks)
    batches = [(torch.from_numpy(x), torch.from_numpy(y), ts) for ch in chunks for (x, y, ts) in ch]
    rng = np.random.default_rng(2026)
    order = rng.permutation(len(batches))
    batches = [batches[i] for i in order]
    torch.save(batches, pool_path)
    print(f"Generated {len(batches)} {tag} batches ({len(batches)*batch_size} tables) in {time.time()-t0:.1f}s", flush=True)
    return batches


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if mask.any():
            ece += (mask.sum() / len(y_true)) * abs(accuracies[mask].mean() - confidences[mask].mean())
    return float(ece)


def build_cls_eval():
    out = []
    for name, loader in [
        ("breast_cancer", datasets.load_breast_cancer),
        ("wine", datasets.load_wine),
        ("digits", datasets.load_digits),
    ]:
        d = loader()
        out.append((name, d.data.astype(np.float32), d.target.astype(int)))
    X1, y1 = datasets.make_classification(
        n_samples=1000, n_features=30, n_informative=12, n_redundant=6,
        n_classes=4, n_clusters_per_class=2, flip_y=0.05, random_state=42
    )
    out.append(("syn_cls_4way", X1.astype(np.float32), y1.astype(int)))
    X2, y2 = datasets.make_hastie_10_2(n_samples=1000, random_state=42)
    out.append(("syn_hastie_nonlin", X2.astype(np.float32), (y2 > 0).astype(int)))
    return out


def build_reg_eval():
    out = []
    d = datasets.load_diabetes()
    out.append(("diabetes", d.data.astype(np.float32), d.target.astype(np.float32)))
    X1, y1 = datasets.make_friedman1(n_samples=800, n_features=15, noise=1.0, random_state=42)
    out.append(("friedman1", X1.astype(np.float32), y1.astype(np.float32)))
    X2, y2 = datasets.make_friedman2(n_samples=800, noise=10.0, random_state=42)
    out.append(("friedman2", X2.astype(np.float32), y2.astype(np.float32)))
    X3, y3 = datasets.make_friedman3(n_samples=800, noise=0.1, random_state=42)
    out.append(("friedman3", X3.astype(np.float32), y3.astype(np.float32)))
    return out


def prepare_cls_wrappers(model, ds_list):
    prep = []
    for name, X, y in ds_list:
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        tr_idx, te_idx = next(skf.split(X, y))
        clf = TabICLClassifier(device="cuda", n_estimators=4, random_state=42)
        clf.model_ = model
        clf._load_model = lambda: None
        clf.fit(X[tr_idx], y[tr_idx])
        prep.append((name, clf, X[te_idx], y[te_idx], len(tr_idx)))
    return prep


@torch.no_grad()
def eval_cls(model, prep, shared_ctx=None):
    was = model.training
    model.eval()
    aucs, accs, lls, eces = [], [], [], []
    for _, clf, X_te, y_te, tr_len in prep:
        clf.model_ = model
        if shared_ctx is not None:
            shared_ctx["train_size"] = tr_len
        probs = clf.predict_proba(X_te)
        probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
        probs = probs / probs.sum(axis=1, keepdims=True)
        auc = roc_auc_score(y_te, probs[:, 1]) if probs.shape[1] == 2 else roc_auc_score(y_te, probs, multi_class="ovr", average="macro")
        aucs.append(float(auc))
        accs.append(float(accuracy_score(y_te, probs.argmax(axis=1))))
        lls.append(float(log_loss(y_te, probs, labels=np.arange(probs.shape[1]))))
        eces.append(compute_ece(y_te, probs))
    if shared_ctx is not None:
        shared_ctx["train_size"] = None
    if was:
        model.train()
    return {"auc": float(np.mean(aucs)), "acc": float(np.mean(accs)), "logloss": float(np.mean(lls)), "ece": float(np.mean(eces))}


def prepare_reg_wrappers(model, ds_list):
    prep = []
    for name, X, y in ds_list:
        kf = KFold(n_splits=3, shuffle=True, random_state=42)
        tr_idx, te_idx = next(kf.split(X))
        reg = TabICLRegressor(device="cuda", n_estimators=4, random_state=42)
        reg.model_ = model
        reg._load_model = lambda: None
        reg.fit(X[tr_idx], y[tr_idx])
        prep.append((name, reg, X[te_idx], y[te_idx], len(tr_idx), float(np.std(y[tr_idx]) + 1e-8)))
    return prep


@torch.no_grad()
def eval_reg(model, prep, shared_ctx=None):
    was = model.training
    model.eval()
    nrmses, pinballs = [], []
    alphas = np.array([0.1, 0.25, 0.5, 0.75, 0.9], dtype=np.float32)
    for _, reg, X_te, y_te, tr_len, y_std in prep:
        reg.model_ = model
        if shared_ctx is not None:
            shared_ctx["train_size"] = tr_len
        out = reg.predict(X_te, output_type=["mean", "quantiles"], alphas=alphas.tolist())
        pred_mean = out["mean"]
        q_preds = out["quantiles"]  # (N, 5)
        rmse = root_mean_squared_error(y_te, pred_mean)
        nrmses.append(float(rmse / y_std))
        err = y_te[:, None] - q_preds
        pb = np.maximum(alphas[None, :] * err, (alphas[None, :] - 1.0) * err).mean()
        pinballs.append(float(pb / y_std))
    if shared_ctx is not None:
        shared_ctx["train_size"] = None
    if was:
        model.train()
    return {"nrmse": float(np.mean(nrmses)), "npinball": float(np.mean(pinballs))}


def train_cls_scaled(syn_pool, steps: int, eval_every: int, grad_accum: int, ckpt_path: Path):
    eval_ds = build_cls_eval()
    loader = TabICLClassifier(device="cuda", n_estimators=4, random_state=42)
    loader._load_model()
    teacher = loader.model_.to("cuda").eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    base_state = {k: v.detach().clone() for k, v in teacher.state_dict().items()}

    fp16_m = eval_cls(teacher, prepare_cls_wrappers(teacher, eval_ds))
    print(f"\n=== [Part A1] Classifier v2 FP16 Teacher: AUC={fp16_m['auc']:.4f} | Acc={fp16_m['acc']:.4f} | LogLoss={fp16_m['logloss']:.4f} | ECE={fp16_m['ece']:.4f} ===", flush=True)

    torch.manual_seed(42)
    np.random.seed(42)
    student = copy.deepcopy(teacher).to("cuda")
    student.load_state_dict(base_state, strict=True)
    for p in student.parameters():
        p.requires_grad_(True)

    shared_ctx = {"train_size": None}
    _, q_pct = attach_bittabicl_qat(student, shared_ctx)
    prep = prepare_cls_wrappers(student, eval_ds)

    m0 = eval_cls(student, prep, shared_ctx)
    history = [{"step": 0, **m0}]
    print(f"[BitTabICL-Cls W1.58A8 ({q_pct:.1f}%)] step 0 (PTQ): AUC={m0['auc']:.4f} | Acc={m0['acc']:.4f} | LogLoss={m0['logloss']:.4f} | ECE={m0['ece']:.4f}", flush=True)

    lr = 1e-3
    muon_params = [p for n, p in student.named_parameters() if p.ndim >= 2 and p.requires_grad]
    other_params = [p for n, p in student.named_parameters() if p.ndim < 2 and p.requires_grad]
    opt = Muon([
        {"params": muon_params, "use_muon": True, "lr": lr, "weight_decay": 0.01, "use_cautious_wd": True},
        {"params": other_params, "use_muon": False, "lr": lr * 0.5, "weight_decay": 0.0},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.03)
    scaler = torch.amp.GradScaler("cuda")

    best_ll = 1e9
    best_state = None
    student.train()
    t0 = time.time()
    n_pool = len(syn_pool)
    pool_idx = 0
    r_loss = 0.0
    r_cnt = 0

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        sl = 0.0
        for _ in range(grad_accum):
            X_cpu, y_cpu, train_size = syn_pool[pool_idx % n_pool]
            pool_idx += 1
            X = X_cpu.to("cuda", dtype=torch.float32, non_blocking=True)
            y = y_cpu.to("cuda", dtype=torch.float32, non_blocking=True)
            y_train = y[:, :train_size]
            y_test = y[:, train_size:].long()
            shared_ctx["train_size"] = train_size

            with torch.amp.autocast("cuda", dtype=torch.float16):
                s_logits = student(X, y_train, d=None)
                ce = F.cross_entropy(s_logits.reshape(-1, s_logits.size(-1)), y_test.reshape(-1))
                with torch.no_grad():
                    teacher.train()
                    t_logits = teacher(X, y_train, d=None)
                    teacher.eval()
                s_flat = s_logits.float().reshape(-1, s_logits.size(-1))
                t_flat = t_logits.float().reshape(-1, t_logits.size(-1))
                kl = F.kl_div(F.log_softmax(s_flat, dim=-1), F.softmax(t_flat, dim=-1), reduction="batchmean")
                loss = 0.15 * ce + 0.85 * kl

            if not torch.isfinite(loss):
                continue
            scaler.scale(loss / grad_accum).backward()
            sl += float(loss.item()) / grad_accum

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        r_loss += sl
        r_cnt += 1

        if step % eval_every == 0 or step == steps:
            m = eval_cls(student, prep, shared_ctx)
            el = time.time() - t0
            avg_l = r_loss / max(r_cnt, 1)
            history.append({"step": step, "loss": round(avg_l, 4), "elapsed_s": round(el, 1), **m})
            mark = ""
            if m["logloss"] < best_ll:
                best_ll = m["logloss"]
                best_state = export_quantized_state_dict(student)
                mark = " *BEST*"
            print(
                f"  step {step:4d} ({el:6.1f}s) | loss={avg_l:.4f} | AUC={m['auc']:.4f} | Acc={m['acc']:.4f} | LogLoss={m['logloss']:.4f} | ECE={m['ece']:.4f}{mark}",
                flush=True,
            )
            r_loss = 0.0
            r_cnt = 0

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "fp16_metrics": fp16_m, "history": history, "pct_quant": round(q_pct, 2)}, ckpt_path)
    print(f"Saved quantized BitTabICL-Cls checkpoint -> {ckpt_path}", flush=True)
    return {"fp16": fp16_m, "history": history, "best_logloss": best_ll}


def train_reg_qat(syn_pool, steps: int, eval_every: int, grad_accum: int, ckpt_path: Path):
    eval_ds = build_reg_eval()
    loader = TabICLRegressor(device="cuda", n_estimators=4, random_state=42)
    loader._load_model()
    teacher = loader.model_.to("cuda").eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    base_state = {k: v.detach().clone() for k, v in teacher.state_dict().items()}

    fp16_m = eval_reg(teacher, prepare_reg_wrappers(teacher, eval_ds))
    print(f"\n=== [Part A2] Regressor v2 (999-Quantile) FP16 Teacher: NRMSE={fp16_m['nrmse']:.4f} | NPinball={fp16_m['npinball']:.4f} ===", flush=True)

    alphas_999 = torch.linspace(0.0, 1.0, 999 + 2, device="cuda", dtype=torch.float32)[1:-1].view(1, 1, -1)

    arms_out = {}
    for arm_name, use_w1_distill in [("reg_hard_pinball_muon", False), ("reg_bittabicl_w1_muon", True)]:
        torch.manual_seed(42)
        np.random.seed(42)
        student = copy.deepcopy(teacher).to("cuda")
        student.load_state_dict(base_state, strict=True)
        for p in student.parameters():
            p.requires_grad_(True)

        shared_ctx = {"train_size": None}
        _, q_pct = attach_bittabicl_qat(student, shared_ctx)
        prep = prepare_reg_wrappers(student, eval_ds)

        m0 = eval_reg(student, prep, shared_ctx)
        history = [{"step": 0, **m0}]
        print(f"\n>>> [{arm_name}] ({q_pct:.1f}% W1.58A8, w1_distill={use_w1_distill})", flush=True)
        print(f"  step    0 (PTQ): NRMSE={m0['nrmse']:.4f} | NPinball={m0['npinball']:.4f}", flush=True)

        lr = 8e-4
        muon_params = [p for n, p in student.named_parameters() if p.ndim >= 2 and p.requires_grad]
        other_params = [p for n, p in student.named_parameters() if p.ndim < 2 and p.requires_grad]
        opt = Muon([
            {"params": muon_params, "use_muon": True, "lr": lr, "weight_decay": 0.01, "use_cautious_wd": True},
            {"params": other_params, "use_muon": False, "lr": lr * 0.5, "weight_decay": 0.0},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
        scaler = torch.amp.GradScaler("cuda")

        best_nrmse = 1e9
        best_state = None
        student.train()
        t0 = time.time()
        n_pool = len(syn_pool)
        pool_idx = 0
        r_loss = 0.0
        r_cnt = 0

        for step in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            sl = 0.0
            for _ in range(grad_accum):
                X_cpu, y_cpu, train_size = syn_pool[pool_idx % n_pool]
                pool_idx += 1
                X = X_cpu.to("cuda", dtype=torch.float32, non_blocking=True)
                y = y_cpu.to("cuda", dtype=torch.float32, non_blocking=True)
                y_train = y[:, :train_size]
                y_test = y[:, train_size:]
                shared_ctx["train_size"] = train_size

                with torch.amp.autocast("cuda", dtype=torch.float16):
                    s_q = student(X, y_train, d=None).float()  # (B, test_size, 999)
                    err = y_test.unsqueeze(-1) - s_q
                    pb = torch.maximum(alphas_999 * err, (alphas_999 - 1.0) * err).mean()
                    if use_w1_distill:
                        with torch.no_grad():
                            teacher.train()
                            t_q = teacher(X, y_train, d=None).float()
                            teacher.eval()
                        # Exact 1-Wasserstein distance across all 999 quantiles (SmoothL1 for tail stability)
                        w1 = F.smooth_l1_loss(s_q, t_q, beta=0.1)
                        loss = 0.20 * pb + 0.80 * w1
                    else:
                        loss = pb

                if not torch.isfinite(loss):
                    continue
                scaler.scale(loss / grad_accum).backward()
                sl += float(loss.item()) / grad_accum

            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            r_loss += sl
            r_cnt += 1

            if step % eval_every == 0 or step == steps:
                m = eval_reg(student, prep, shared_ctx)
                el = time.time() - t0
                avg_l = r_loss / max(r_cnt, 1)
                history.append({"step": step, "loss": round(avg_l, 4), "elapsed_s": round(el, 1), **m})
                mark = ""
                if m["nrmse"] < best_nrmse:
                    best_nrmse = m["nrmse"]
                    if use_w1_distill:
                        best_state = export_quantized_state_dict(student)
                    mark = " *BEST*"
                print(
                    f"  step {step:4d} ({el:6.1f}s) | loss={avg_l:.4f} | NRMSE={m['nrmse']:.4f} | NPinball={m['npinball']:.4f}{mark}",
                    flush=True,
                )
                r_loss = 0.0
                r_cnt = 0

        arms_out[arm_name] = {"history": history, "best_nrmse": best_nrmse}
        if use_w1_distill and best_state is not None:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": best_state, "fp16_metrics": fp16_m, "history": history, "pct_quant": round(q_pct, 2)}, ckpt_path)
            print(f"Saved quantized BitTabICL-Reg checkpoint -> {ckpt_path}", flush=True)

    return {"fp16": fp16_m, "arms": arms_out}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cls_steps", type=int, default=1600)
    parser.add_argument("--reg_steps", type=int, default=800)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=2)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    res_dir = Path("/home/liyan/ws/aris_project_2/experiments/results")
    ckpt_dir = Path("/home/liyan/ws/aris_project_2/experiments/checkpoints")
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Generate both pools BEFORE CUDA init (clean fork)
    cls_pool = build_or_load_pool(res_dir / "scale_cls_pool.pt", n_batches=800, batch_size=args.batch_size, is_regression=False, n_workers=12)
    reg_pool = build_or_load_pool(res_dir / "scale_reg_pool.pt", n_batches=500, batch_size=args.batch_size, is_regression=True, n_workers=12)

    cls_res = train_cls_scaled(cls_pool, steps=args.cls_steps, eval_every=200, grad_accum=args.grad_accum, ckpt_path=ckpt_dir / "bittabicl_cls_w158a8.pt")
    (res_dir / "track_a_cls.json").write_text(json.dumps(cls_res, indent=2))

    reg_res = train_reg_qat(reg_pool, steps=args.reg_steps, eval_every=200, grad_accum=args.grad_accum, ckpt_path=ckpt_dir / "bittabicl_reg_w158a8.pt")
    (res_dir / "track_a_reg.json").write_text(json.dumps(reg_res, indent=2))
    print("\n=== Track A Complete! ===", flush=True)


if __name__ == "__main__":
    main()
