"""M1: Stage-wise and bit-width PTQ sensitivity & calibration collapse diagnostic on TabICLv2.

Tests per-channel W4 / W3 / W2 and BitNet 1.58-bit ternary PTQ across TabICLv2's
heterogeneous stages (col_embedder, row_interactor, icl_core, ssmax, decoder, all)
plus per-layer ICL sensitivity on RTX 2080 Ti.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch
from sklearn import datasets
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import StratifiedKFold, KFold

from tabicl import TabICLClassifier, TabICLRegressor


def quantize_weight(w: torch.Tensor, mode: str) -> torch.Tensor:
    """Apply symmetric per-output-channel PTQ or BitNet 1.58-bit absmean ternary quantization."""
    if mode == "fp16":
        return w
    if w.ndim < 2:
        return w

    w_f = w.float()
    if mode == "w1.58_pc":
        # BitNet b1.58 per-channel absmean ternary {-1, 0, 1}
        scale = w_f.abs().mean(dim=-1, keepdim=True).clamp(min=1e-8)
        q = torch.clamp(torch.round(w_f / scale), -1.0, 1.0)
        return (q * scale).to(w.dtype)
    elif mode == "w1.58_pt":
        # BitNet b1.58 per-tensor absmean ternary {-1, 0, 1}
        scale = w_f.abs().mean().clamp(min=1e-8)
        q = torch.clamp(torch.round(w_f / scale), -1.0, 1.0)
        return (q * scale).to(w.dtype)
    elif mode in ("w4", "w3", "w2"):
        bits = int(mode[1:])
        qmax = (1 << (bits - 1)) - 1  # w4->7, w3->3, w2->1
        if bits == 2:
            # 2-bit symmetric {-1, 0, 1} is 3 levels; use asymmetric 4-level uniform for true 2-bit
            w_min = w_f.amin(dim=-1, keepdim=True)
            w_max = w_f.amax(dim=-1, keepdim=True)
            scale = ((w_max - w_min) / 3.0).clamp(min=1e-8)
            q = torch.clamp(torch.round((w_f - w_min) / scale), 0.0, 3.0)
            return (q * scale + w_min).to(w.dtype)
        max_val = w_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = max_val / float(qmax)
        q = torch.clamp(torch.round(w_f / scale), -qmax, qmax)
        return (q * scale).to(w.dtype)
    else:
        raise ValueError(f"Unknown mode: {mode}")


def param_matches_scope(name: str, scope: str) -> bool:
    """Match weight tensors (Linear + MultiheadAttention in_proj_weight) to a stage scope."""
    if not (name.endswith(".weight") or name.endswith(".in_proj_weight")):
        return False
    if "norm" in name.lower() or ".ln." in name:
        return False

    if scope == "ALL":
        return True
    elif scope == "ICL_CORE":
        return (
            name.startswith("icl_predictor.tf_icl.")
            and "ssmax" not in name
            and ("in_proj_weight" in name or "out_proj.weight" in name or "linear1.weight" in name or "linear2.weight" in name)
        )
    elif scope == "COL_ONLY":
        return name.startswith("col_embedder.") and "ssmax" not in name
    elif scope == "ROW_ONLY":
        return name.startswith("row_interactor.")
    elif scope == "SSMAX_ONLY":
        return "ssmax" in name
    elif scope == "DECODER_ONLY":
        return name.startswith("icl_predictor.decoder.") or name.startswith("icl_predictor.y_encoder.")
    elif scope.startswith("ICL_BLOCK_"):
        blk = scope.split("_")[-1]
        return (
            name.startswith(f"icl_predictor.tf_icl.blocks.{blk}.")
            and "ssmax" not in name
            and ("in_proj_weight" in name or "out_proj.weight" in name or "linear1.weight" in name or "linear2.weight" in name)
        )
    else:
        raise ValueError(f"Unknown scope: {scope}")


def apply_ptq(model: torch.nn.Module, orig_state: Dict[str, torch.Tensor], scope: str, mode: str) -> Tuple[int, float]:
    """Restore orig_state and apply PTQ to matching weight tensors."""
    model.load_state_dict(orig_state, strict=True)
    if mode == "fp16":
        return 0, 0.0
    total_params = sum(p.numel() for p in model.parameters())
    q_params = 0
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim >= 2 and param_matches_scope(name, scope):
                param.copy_(quantize_weight(param.data, mode))
                q_params += param.numel()
    return q_params, 100.0 * q_params / total_params


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error for multi-class or binary probabilities."""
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


def build_cls_datasets() -> List[Tuple[str, np.ndarray, np.ndarray]]:
    out = []
    for name, loader in [
        ("breast_cancer", datasets.load_breast_cancer),
        ("wine", datasets.load_wine),
        ("digits", datasets.load_digits),
    ]:
        d = loader()
        out.append((name, d.data.astype(np.float32), d.target.astype(int)))
    # Add two challenging non-linear synthetic tabular classification tasks
    X1, y1 = datasets.make_classification(
        n_samples=1000, n_features=30, n_informative=12, n_redundant=6,
        n_classes=4, n_clusters_per_class=2, flip_y=0.05, random_state=42
    )
    out.append(("syn_cls_4way", X1.astype(np.float32), y1.astype(int)))
    X2, y2 = datasets.make_hastie_10_2(n_samples=1000, random_state=42)
    out.append(("syn_hastie_nonlin", X2.astype(np.float32), (y2 > 0).astype(int)))
    return out


def build_reg_datasets() -> List[Tuple[str, np.ndarray, np.ndarray]]:
    out = []
    d = datasets.load_diabetes()
    out.append(("diabetes", d.data.astype(np.float32), d.target.astype(np.float32)))
    X1, y1 = datasets.make_friedman1(n_samples=800, n_features=15, noise=1.0, random_state=42)
    out.append(("friedman1", X1.astype(np.float32), y1.astype(np.float32)))
    X2, y2 = datasets.make_friedman2(n_samples=800, noise=10.0, random_state=42)
    out.append(("friedman2", X2.astype(np.float32), y2.astype(np.float32)))
    return out


def prepare_cls_wrappers(shared_model: torch.nn.Module, ds_list: List[Tuple[str, np.ndarray, np.ndarray]]):
    """Fit preprocessing once per dataset while sharing a single in-memory TabICL model."""
    prepared = []
    for name, X, y in ds_list:
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        train_idx, test_idx = next(skf.split(X, y))
        clf = TabICLClassifier(device="cuda", n_estimators=4, random_state=42)
        clf.model_ = shared_model
        clf._load_model = lambda: None
        clf.fit(X[train_idx], y[train_idx])
        prepared.append((name, clf, X[test_idx], y[test_idx]))
    return prepared


def eval_classifier(prepared) -> Dict[str, float]:
    aucs, accs, lls, eces = [], [], [], []
    for _, clf, X_te, y_te in prepared:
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
    return {
        "auc": float(np.mean(aucs)),
        "acc": float(np.mean(accs)),
        "logloss": float(np.mean(lls)),
        "ece": float(np.mean(eces)),
    }


def prepare_reg_wrappers(shared_model: torch.nn.Module, ds_list: List[Tuple[str, np.ndarray, np.ndarray]]):
    prepared = []
    for name, X, y in ds_list:
        kf = KFold(n_splits=3, shuffle=True, random_state=42)
        train_idx, test_idx = next(kf.split(X))
        reg = TabICLRegressor(device="cuda", n_estimators=4, random_state=42)
        reg.model_ = shared_model
        reg._load_model = lambda: None
        reg.fit(X[train_idx], y[train_idx])
        prepared.append((name, reg, X[test_idx], y[test_idx], float(np.std(y[train_idx]) + 1e-8)))
    return prepared


def eval_regressor(prepared) -> Dict[str, float]:
    nrmses = []
    for _, reg, X_te, y_te, y_std in prepared:
        pred = reg.predict(X_te)
        rmse = root_mean_squared_error(y_te, pred)
        nrmses.append(float(rmse / y_std))
    return {"nrmse": float(np.mean(nrmses))}


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    out_dir = Path("/home/liyan/ws/aris_project_2/experiments/results")
    out_dir.mkdir(parents=True, exist_ok=True)

    cls_ds = build_cls_datasets()
    reg_ds = build_reg_datasets()

    # Load Classifier once
    clf_loader = TabICLClassifier(device="cuda", n_estimators=4, random_state=42)
    clf_loader._load_model()
    cls_model = clf_loader.model_.to("cuda")
    orig_cls_state = {k: v.detach().clone() for k, v in cls_model.state_dict().items()}
    cls_prepared = prepare_cls_wrappers(cls_model, cls_ds)

    results = {"classifier": {}, "regressor": {}, "icl_per_block_w1.58": {}}

    print("=== [Part 1] TabICLv2 Classifier Stage-Wise PTQ Diagnostic (5 datasets) ===", flush=True)
    print(f"{'Scope':14s} | {'Mode':8s} | {'%Quant':6s} | {'AUC':7s} | {'Acc':7s} | {'LogLoss':7s} | {'ECE':7s}", flush=True)
    print("-" * 74, flush=True)

    base_metrics = eval_classifier(cls_prepared)
    results["classifier"]["FP16"] = base_metrics
    print(f"{'FP16_BASE':14s} | {'fp16':8s} | {'0.0%':>6s} | {base_metrics['auc']:.4f}  | {base_metrics['acc']:.4f}  | {base_metrics['logloss']:.4f}  | {base_metrics['ece']:.4f}", flush=True)

    configs = [
        ("ALL", "w4"), ("ALL", "w3"), ("ALL", "w2"), ("ALL", "w1.58_pc"), ("ALL", "w1.58_pt"),
        ("ICL_CORE", "w4"), ("ICL_CORE", "w3"), ("ICL_CORE", "w2"), ("ICL_CORE", "w1.58_pc"),
        ("COL_ONLY", "w2"), ("COL_ONLY", "w1.58_pc"),
        ("ROW_ONLY", "w2"), ("ROW_ONLY", "w1.58_pc"),
        ("SSMAX_ONLY", "w2"), ("SSMAX_ONLY", "w1.58_pc"),
        ("DECODER_ONLY", "w2"), ("DECODER_ONLY", "w1.58_pc"),
    ]
    for scope, mode in configs:
        _, pct = apply_ptq(cls_model, orig_cls_state, scope, mode)
        m = eval_classifier(cls_prepared)
        key = f"{scope}__{mode}"
        results["classifier"][key] = {"pct_quant": round(pct, 2), **m}
        print(f"{scope:14s} | {mode:8s} | {pct:5.1f}% | {m['auc']:.4f}  | {m['acc']:.4f}  | {m['logloss']:.4f}  | {m['ece']:.4f}", flush=True)

    print("\n=== [Part 2] Per-Block (ICL Block 0..11) 1.58-bit Sensitivity ===", flush=True)
    for blk in range(12):
        scope = f"ICL_BLOCK_{blk}"
        _, pct = apply_ptq(cls_model, orig_cls_state, scope, "w1.58_pc")
        m = eval_classifier(cls_prepared)
        results["icl_per_block_w1.58"][f"block_{blk}"] = m
        d_auc = m["auc"] - base_metrics["auc"]
        d_ll = m["logloss"] - base_metrics["logloss"]
        print(f"  Block {blk:2d} (7.6%): AUC={m['auc']:.4f} ({d_auc:+.4f}) | LogLoss={m['logloss']:.4f} ({d_ll:+.4f}) | ECE={m['ece']:.4f}", flush=True)

    # Load Regressor once
    reg_loader = TabICLRegressor(device="cuda", n_estimators=4, random_state=42)
    reg_loader._load_model()
    reg_model = reg_loader.model_.to("cuda")
    orig_reg_state = {k: v.detach().clone() for k, v in reg_model.state_dict().items()}
    reg_prepared = prepare_reg_wrappers(reg_model, reg_ds)

    print("\n=== [Part 3] TabICLv2 Regressor Stage-Wise PTQ Diagnostic (3 datasets, NRMSE ↓) ===", flush=True)
    base_reg = eval_regressor(reg_prepared)
    results["regressor"]["FP16"] = base_reg
    print(f"  {'FP16_BASE':14s} | {'fp16':8s} |   0.0% | NRMSE={base_reg['nrmse']:.4f}", flush=True)
    for scope, mode in [
        ("ALL", "w4"), ("ALL", "w3"), ("ALL", "w2"), ("ALL", "w1.58_pc"),
        ("ICL_CORE", "w4"), ("ICL_CORE", "w3"), ("ICL_CORE", "w2"), ("ICL_CORE", "w1.58_pc"),
        ("COL_ONLY", "w1.58_pc"), ("ROW_ONLY", "w1.58_pc"), ("SSMAX_ONLY", "w1.58_pc"), ("DECODER_ONLY", "w1.58_pc"),
    ]:
        _, pct = apply_ptq(reg_model, orig_reg_state, scope, mode)
        mr = eval_regressor(reg_prepared)
        results["regressor"][f"{scope}__{mode}"] = {"pct_quant": round(pct, 2), **mr}
        print(f"  {scope:14s} | {mode:8s} | {pct:5.1f}% | NRMSE={mr['nrmse']:.4f} ({mr['nrmse'] - base_reg['nrmse']:+.4f})", flush=True)

    out_path = out_dir / "m1_ptq_diagnostic.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full diagnostic JSON to: {out_path}")


if __name__ == "__main__":
    main()
