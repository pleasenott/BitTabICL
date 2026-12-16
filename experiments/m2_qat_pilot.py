"""M2: Continual QAT Pilot for BitTabICL (W1.58A8) on RTX 2080 Ti.

Compares 4 arms on TabICLv2 Classifier (27.55M params) using TabICLv2's offline
synthetic priors (graph_scm + mlp_scm):
  1. naive_all_hard_adamw      : Uniform ALL (99.5%) W1.58A8 + Hard CE + AdamW
  2. stage_icl_hard_adamw      : Stage-aware ICL_CORE (91.3%) W1.58A8 + Hard CE + AdamW
  3. bittabicl_kl_adamw        : Stage-aware ICL_CORE (91.3%) W1.58A8 + Posterior KL Distill + AdamW
  4. bittabicl_kl_muon         : Stage-aware ICL_CORE (91.3%) W1.58A8 + Posterior KL Distill + Muon
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as parametrize
from sklearn import datasets
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

# Lightweight shim so tabicl.prior imports cleanly without optional xgboost binary
if "xgboost" not in sys.modules:
    _xgb_mod = types.ModuleType("xgboost")

    class _ETShim(ExtraTreesRegressor):
        def __init__(self, **kwargs):
            super().__init__(
                n_estimators=min(int(kwargs.get("n_estimators", 10)), 10),
                max_depth=kwargs.get("max_depth", 4),
                n_jobs=1,
            )

    _xgb_mod.XGBRegressor = _ETShim
    sys.modules["xgboost"] = _xgb_mod

from tabicl import TabICLClassifier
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
    """Symmetric per-token (or train-test shared-scale) INT8 activation quantization with STE."""
    x_f = x.float()
    if shared_train_len is not None and x_f.ndim >= 2 and x_f.shape[-2] > shared_train_len:
        # Shared-scale alignment: derive scale from training context rows and apply to all rows
        train_slice = x_f[..., :shared_train_len, :]
        # Per-table global absmax over training rows (shared across train & test)
        max_val = train_slice.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-5)
    else:
        max_val = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    scale = max_val / 127.0
    x_q = torch.clamp(torch.round(x_f / scale), -127.0, 127.0) * scale
    x_q = x_q.to(x.dtype)
    return x + (x_q - x).detach()


def _matches_scope(full_name: str, scope: str) -> bool:
    if "norm" in full_name.lower() or full_name.endswith(".ln"):
        return False
    if scope == "ALL":
        return True
    if scope == "ICL_CORE":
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
    raise ValueError(f"Unknown scope: {scope}")


def attach_qat(model: nn.Module, scope: str, act_quant: bool = True, shared_scale_ctx: dict | None = None) -> Tuple[int, float]:
    """Attach Bit158WeightSTE parametrizations + INT8 activation STE hooks to TabICL."""
    total_params = sum(p.numel() for p in model.parameters())
    q_params = 0

    for full_name, mod in list(model.named_modules()):
        if not _matches_scope(full_name, scope):
            continue

        if isinstance(mod, MultiheadAttention):
            if hasattr(mod, "in_proj_weight") and mod.in_proj_weight is not None:
                q_params += mod.in_proj_weight.numel()
                parametrize.register_parametrization(mod, "in_proj_weight", Bit158WeightSTE())
            if act_quant:
                is_icl = full_name.startswith("icl_predictor.tf_icl.")

                def _mha_pre_hook(m, args, kwargs, _is_icl=is_icl):
                    tr_len = shared_scale_ctx.get("train_size") if (_is_icl and shared_scale_ctx is not None) else None
                    new_args = list(args)
                    if len(new_args) >= 1 and torch.is_tensor(new_args[0]):
                        new_args[0] = quantize_act_int8_ste(new_args[0], tr_len)
                    if len(new_args) >= 2 and torch.is_tensor(new_args[1]):
                        new_args[1] = quantize_act_int8_ste(new_args[1], tr_len)
                    if len(new_args) >= 3 and torch.is_tensor(new_args[2]):
                        new_args[2] = quantize_act_int8_ste(new_args[2], tr_len)
                    return tuple(new_args), kwargs

                mod.register_forward_pre_hook(_mha_pre_hook, with_kwargs=True)

        elif isinstance(mod, nn.Linear):
            q_params += mod.weight.numel()
            parametrize.register_parametrization(mod, "weight", Bit158WeightSTE())
            if act_quant:
                is_icl = full_name.startswith("icl_predictor.tf_icl.")

                def _lin_pre_hook(m, args, _is_icl=is_icl):
                    tr_len = shared_scale_ctx.get("train_size") if (_is_icl and shared_scale_ctx is not None) else None
                    x = args[0]
                    if torch.is_tensor(x):
                        return (quantize_act_int8_ste(x, tr_len),) + args[1:]
                    return args

                mod.register_forward_pre_hook(_lin_pre_hook)

    return q_params, 100.0 * q_params / total_params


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


def build_eval_datasets() -> List[Tuple[str, np.ndarray, np.ndarray]]:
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


def prepare_eval_wrappers(model: nn.Module, ds_list):
    prepared = []
    for name, X, y in ds_list:
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        tr_idx, te_idx = next(skf.split(X, y))
        clf = TabICLClassifier(device="cuda", n_estimators=4, random_state=42)
        clf.model_ = model
        clf._load_model = lambda: None
        clf.fit(X[tr_idx], y[tr_idx])
        prepared.append((name, clf, X[te_idx], y[te_idx], len(tr_idx)))
    return prepared


@torch.no_grad()
def evaluate_model(model: nn.Module, prepared, shared_scale_ctx: dict | None = None) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    aucs, accs, lls, eces = [], [], [], []
    for _, clf, X_te, y_te, tr_len in prepared:
        clf.model_ = model
        if shared_scale_ctx is not None:
            shared_scale_ctx["train_size"] = tr_len
        probs = clf.predict_proba(X_te)
        probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
        probs = probs / probs.sum(axis=1, keepdims=True)
        if probs.shape[1] == 2:
            auc = roc_auc_score(y_te, probs[:, 1])
        else:
            auc = roc_auc_score(y_te, probs, multi_class="ovr", average="macro")
        aucs.append(float(auc))
        accs.append(float(accuracy_score(y_te, probs.argmax(axis=1))))
        lls.append(float(log_loss(y_te, probs, labels=np.arange(probs.shape[1]))))
        eces.append(compute_ece(y_te, probs))
    if shared_scale_ctx is not None:
        shared_scale_ctx["train_size"] = None
    if was_training:
        model.train()
    return {
        "auc": float(np.mean(aucs)),
        "acc": float(np.mean(accs)),
        "logloss": float(np.mean(lls)),
        "ece": float(np.mean(eces)),
    }


def _gen_worker(args):
    worker_seed, n_batches, batch_size, prior_type = args
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)
    ds = PriorDataset(
        batch_size=batch_size,
        min_features=4,
        max_features=32,
        min_seq_len=128,
        max_seq_len=384,
        max_classes=10,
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
            if train_size <= 4 or seq_len - train_size <= 4:
                continue
            out.append(
                (
                    X[:, :seq_len, :max_feat].to(torch.float16).contiguous(),
                    y[:, :seq_len].to(torch.int16).contiguous(),
                    train_size,
                )
            )
        except Exception:
            continue
    return out


def build_or_load_syn_pool(pool_path: Path, n_batches: int = 400, batch_size: int = 4, n_workers: int = 8):
    """Pre-generate a shared, reproducible pool of TabICLv2 synthetic batches (mlp_scm + tree_scm) across CPU cores."""
    if pool_path.exists():
        print(f"Loading cached synthetic pool from {pool_path}...", flush=True)
        return torch.load(pool_path, weights_only=False)

    import multiprocessing as mp

    t0 = time.time()
    per_w = max(1, (n_batches + n_workers - 1) // n_workers)
    tasks = []
    for w in range(n_workers):
        # Mix 75% mlp_scm + 25% tree_scm (ExtraTrees shim) for rich structural diversity & fast CPU generation
        pt = "mlp_scm" if (w % 4 != 3) else "tree_scm"
        tasks.append((1000 + w * 97, per_w, batch_size, pt))

    print(f"Generating ~{n_batches} synthetic batches ({n_batches * batch_size} tables) on {n_workers} CPU cores...", flush=True)
    ctx = mp.get_context("fork")
    with ctx.Pool(n_workers) as pool:
        chunks = pool.map(_gen_worker, tasks)

    batches = [b for ch in chunks for b in ch]
    rng = np.random.default_rng(42)
    order = rng.permutation(len(batches))
    batches = [batches[i] for i in order]
    torch.save(batches, pool_path)
    print(f"Generated & cached {len(batches)} batches ({len(batches)*batch_size} tables) in {time.time()-t0:.1f}s!", flush=True)
    return batches


def run_arm(
    arm_name: str,
    teacher: nn.Module,
    base_state: Dict[str, torch.Tensor],
    eval_ds,
    syn_pool: List[Tuple[torch.Tensor, torch.Tensor, int]],
    scope: str,
    use_kl: bool,
    optimizer_type: str,
    steps: int,
    eval_every: int,
    grad_accum: int,
    lr: float,
    seed: int = 42,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Fresh copy of student initialized from FP16 pretrained checkpoint
    student = copy.deepcopy(teacher).to("cuda")
    student.load_state_dict(base_state, strict=True)
    for p in student.parameters():
        p.requires_grad_(True)

    shared_ctx = {"train_size": None}
    q_params, q_pct = attach_qat(student, scope=scope, act_quant=True, shared_scale_ctx=shared_ctx)
    prepared = prepare_eval_wrappers(student, eval_ds)

    # Step 0 (PTQ baseline with W1.58A8)
    m0 = evaluate_model(student, prepared, shared_ctx)
    history = [{"step": 0, **m0}]
    print(
        f"\n>>> [{arm_name}] scope={scope} ({q_pct:.1f}% W1.58A8) kl={use_kl} opt={optimizer_type} lr={lr}",
        flush=True,
    )
    print(
        f"  step   0 (PTQ): AUC={m0['auc']:.4f} | Acc={m0['acc']:.4f} | LogLoss={m0['logloss']:.4f} | ECE={m0['ece']:.4f}",
        flush=True,
    )

    # Optimizer
    if optimizer_type == "adamw":
        opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.01)
    elif optimizer_type == "muon":
        muon_params = [p for n, p in student.named_parameters() if p.ndim >= 2 and p.requires_grad]
        other_params = [p for n, p in student.named_parameters() if p.ndim < 2 and p.requires_grad]
        opt = Muon(
            [
                {"params": muon_params, "use_muon": True, "lr": lr, "weight_decay": 0.01, "use_cautious_wd": True},
                {"params": other_params, "use_muon": False, "lr": lr * 0.5, "weight_decay": 0.0},
            ]
        )
    else:
        raise ValueError(optimizer_type)

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)
    scaler = torch.amp.GradScaler("cuda")

    student.train()
    teacher.eval()
    t0 = time.time()
    running_loss = 0.0
    valid_steps = 0
    pool_idx = 0
    n_pool = len(syn_pool)

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            X_cpu, y_cpu, train_size = syn_pool[pool_idx % n_pool]
            pool_idx += 1
            X = X_cpu.to("cuda", dtype=torch.float32, non_blocking=True)
            y = y_cpu.to("cuda", dtype=torch.float32, non_blocking=True)

            y_train = y[:, :train_size]
            y_test = y[:, train_size:].long()
            shared_ctx["train_size"] = train_size

            with torch.amp.autocast("cuda", dtype=torch.float16):
                student_logits = student(X, y_train, d=None)  # (B, test_size, max_classes)
                ce = F.cross_entropy(
                    student_logits.reshape(-1, student_logits.size(-1)),
                    y_test.reshape(-1),
                )
                if use_kl:
                    with torch.no_grad():
                        # TabICLv2 has dropout=0.0; training mode routes through _train_forward -> (B, test_size, max_classes)
                        teacher.train()
                        teacher_logits = teacher(X, y_train, d=None)
                        teacher.eval()
                    T = 1.0
                    s_flat = student_logits.float().reshape(-1, student_logits.size(-1))
                    t_flat = teacher_logits.float().reshape(-1, teacher_logits.size(-1))
                    log_p_s = F.log_softmax(s_flat / T, dim=-1)
                    p_t = F.softmax(t_flat / T, dim=-1)
                    kl = F.kl_div(log_p_s, p_t, reduction="batchmean") * (T * T)
                    loss = 0.20 * ce + 0.80 * kl
                else:
                    loss = ce

            if not torch.isfinite(loss):
                continue
            scaler.scale(loss / grad_accum).backward()
            step_loss += float(loss.item()) / grad_accum

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        running_loss += step_loss
        valid_steps += 1

        if step % eval_every == 0 or step == steps:
            m = evaluate_model(student, prepared, shared_ctx)
            avg_l = running_loss / max(valid_steps, 1)
            elapsed = time.time() - t0
            history.append({"step": step, "train_loss": round(avg_l, 4), "elapsed_s": round(elapsed, 1), **m})
            print(
                f"  step {step:4d} ({elapsed:5.1f}s) | loss={avg_l:.4f} | AUC={m['auc']:.4f} | Acc={m['acc']:.4f} | LogLoss={m['logloss']:.4f} | ECE={m['ece']:.4f}",
                flush=True,
            )
            running_loss = 0.0
            valid_steps = 0

    return {
        "arm": arm_name,
        "scope": scope,
        "pct_quant": round(q_pct, 2),
        "use_kl": use_kl,
        "optimizer": optimizer_type,
        "lr": lr,
        "history": history,
        "final": history[-1],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--eval_every", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--pool_batches", type=int, default=400)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    out_dir = Path("/home/liyan/ws/aris_project_2/experiments/results")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-generate shared synthetic pool BEFORE initializing CUDA (safe fork)
    syn_pool = build_or_load_syn_pool(
        out_dir / "pilot_syn_pool.pt",
        n_batches=args.pool_batches,
        batch_size=args.batch_size,
        n_workers=8,
    )

    eval_ds = build_eval_datasets()

    # Load frozen FP16 teacher once
    loader = TabICLClassifier(device="cuda", n_estimators=4, random_state=42)
    loader._load_model()
    teacher = loader.model_.to("cuda")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    base_state = {k: v.detach().clone() for k, v in teacher.state_dict().items()}

    # Evaluate FP16 teacher
    teacher_prep = prepare_eval_wrappers(teacher, eval_ds)
    fp16_m = evaluate_model(teacher, teacher_prep)
    print(
        f"=== FP16 Teacher Baseline: AUC={fp16_m['auc']:.4f} | Acc={fp16_m['acc']:.4f} | LogLoss={fp16_m['logloss']:.4f} | ECE={fp16_m['ece']:.4f} ===",
        flush=True,
    )

    arms = [
        ("1_naive_all_hard_adamw", "ALL", False, "adamw", 3e-4),
        ("2_stage_icl_hard_adamw", "ICL_CORE", False, "adamw", 3e-4),
        ("3_bittabicl_kl_adamw", "ICL_CORE", True, "adamw", 3e-4),
        ("4_bittabicl_kl_muon", "ICL_CORE", True, "muon", 1e-3),
    ]

    res_file = out_dir / "m2_qat_pilot.json"
    if res_file.exists():
        all_res = json.loads(res_file.read_text())
        done_names = {r["arm"] for r in all_res.get("arms", [])}
        print(f"Resuming from {res_file}; already done: {sorted(done_names)}", flush=True)
    else:
        all_res = {"fp16_teacher": fp16_m, "config": vars(args), "arms": []}
        done_names = set()

    for name, scope, use_kl, opt_name, lr in arms:
        if name in done_names:
            continue
        res = run_arm(
            arm_name=name,
            teacher=teacher,
            base_state=base_state,
            eval_ds=eval_ds,
            syn_pool=syn_pool,
            scope=scope,
            use_kl=use_kl,
            optimizer_type=opt_name,
            steps=args.steps,
            eval_every=args.eval_every,
            grad_accum=args.grad_accum,
            lr=lr,
        )
        all_res["arms"].append(res)
        res_file.write_text(json.dumps(all_res, indent=2))

    print("\n=== M2 Pilot Summary (W1.58A8) ===", flush=True)
    print(f"{'Method':26s} | {'AUC':7s} | {'Acc':7s} | {'LogLoss':7s} | {'ECE':7s}", flush=True)
    print("-" * 68, flush=True)
    print(
        f"{'FP16 Teacher':26s} | {fp16_m['auc']:.4f}  | {fp16_m['acc']:.4f}  | {fp16_m['logloss']:.4f}  | {fp16_m['ece']:.4f}",
        flush=True,
    )
    for r in all_res["arms"]:
        f = r["final"]
        print(
            f"{r['arm']:26s} | {f['auc']:.4f}  | {f['acc']:.4f}  | {f['logloss']:.4f}  | {f['ece']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
