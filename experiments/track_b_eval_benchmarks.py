"""Track B: Real-World TabArena / OpenML Benchmark Evaluation for BitTabICL.

Evaluates on all locally cached datasets in experiments/benchmarks/ (downloaded via
experiments/download_benchmarks.py):
  - Classification: FP16 TabICLv2, PTQ W4 (ALL), PTQ W1.58 (ALL), PTQ W1.58 (ICL_CORE),
                    Trained BitTabICL W1.58A8 (from Track A), LightGBM, CatBoost
  - Regression    : FP16 TabICLv2, PTQ W4 (ALL), PTQ W4 (ICL_CORE), PTQ W1.58 (ICL_CORE),
                    Trained BitTabICL-Reg W1.58A8 (from Track A), LightGBM, CatBoost

Usage (after running download_benchmarks.py):
    export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
    /home/liyan/ws/aris_project_2/.conda/bittabicl/bin/python experiments/track_b_eval_benchmarks.py
"""
from __future__ import annotations

import copy
import json
import os
import pickle
import warnings
from pathlib import Path
from typing import Dict, List

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

from tabicl import TabICLClassifier, TabICLRegressor
from m1_ptq_diagnostic import apply_ptq, compute_ece


BENCH_DIR = Path("/home/liyan/ws/aris_project_2/experiments/benchmarks")
CKPT_DIR = Path("/home/liyan/ws/aris_project_2/experiments/checkpoints")
OUT_DIR = Path("/home/liyan/ws/aris_project_2/experiments/results")


def preprocess_for_gbdt(X_tr: pd.DataFrame, X_te: pd.DataFrame):
    X_tr = X_tr.copy()
    X_te = X_te.copy()
    cat_cols = [c for c in X_tr.columns if str(X_tr[c].dtype) in ("category", "object", "string", "bool")]
    if cat_cols:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X_tr[cat_cols] = enc.fit_transform(X_tr[cat_cols].astype(str))
        X_te[cat_cols] = enc.transform(X_te[cat_cols].astype(str))
    X_tr = X_tr.apply(pd.to_numeric, errors="coerce").fillna(-999.0).to_numpy(dtype=np.float32)
    X_te = X_te.apply(pd.to_numeric, errors="coerce").fillna(-999.0).to_numpy(dtype=np.float32)
    return X_tr, X_te


def eval_cls_suite(max_rows: int = 4000):
    cls_files = sorted((BENCH_DIR / "openml_cls").glob("*.pkl"))
    if not cls_files:
        print("[Track B] No cached classification datasets found. Run download_benchmarks.py first.")
        return {}

    loader = TabICLClassifier(device="cuda", n_estimators=8, random_state=42)
    loader._load_model()
    base_model = loader.model_.to("cuda").eval()
    fp16_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    bittab_ckpt = CKPT_DIR / "bittabicl_cls_w158a8.pt"
    bittab_state = torch.load(bittab_ckpt, map_location="cuda", weights_only=False)["state_dict"] if bittab_ckpt.exists() else None

    methods = ["FP16_TabICLv2", "PTQ_ALL_W4", "PTQ_ALL_W1.58", "PTQ_ICL_W1.58"]
    if bittab_state is not None:
        methods.append("BitTabICL_W1.58A8")
    methods += ["LightGBM", "CatBoost"]

    per_ds = {}
    agg = {m: {"auc": [], "acc": [], "logloss": [], "ece": []} for m in methods}

    print(f"\n=== [Track B] Evaluating {len(cls_files)} Real OpenML/TabArena Classification Datasets ===", flush=True)
    for fp in cls_files:
        data = pickle.load(open(fp, "rb"))
        name = data["name"]
        X_df = data["X"] if isinstance(data["X"], pd.DataFrame) else pd.DataFrame(data["X"])
        y_raw = np.asarray(data["y"])
        y = LabelEncoder().fit_transform(y_raw.astype(str))

        if len(y) > max_rows:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(y), size=max_rows, replace=False)
            X_df = X_df.iloc[idx].reset_index(drop=True)
            y = y[idx]

        n_classes = len(np.unique(y))
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        tr_idx, te_idx = next(skf.split(X_df, y))
        X_tr, X_te = X_df.iloc[tr_idx], X_df.iloc[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]

        # Fit TabICL preprocessing once per dataset
        clf = TabICLClassifier(device="cuda", n_estimators=8, random_state=42)
        clf.model_ = base_model
        clf._load_model = lambda: None
        clf.fit(X_tr, y_tr)

        per_ds[name] = {}

        def _score(m_name: str, probs: np.ndarray):
            probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
            probs = probs / probs.sum(axis=1, keepdims=True)
            auc = roc_auc_score(y_te, probs[:, 1]) if n_classes == 2 else roc_auc_score(y_te, probs, multi_class="ovr", average="macro")
            acc = accuracy_score(y_te, probs.argmax(axis=1))
            ll = log_loss(y_te, probs, labels=np.arange(n_classes))
            ece = compute_ece(y_te, probs)
            res = {"auc": float(auc), "acc": float(acc), "logloss": float(ll), "ece": float(ece)}
            per_ds[name][m_name] = res
            for k, v in res.items():
                agg[m_name][k].append(v)

        # TabICLv2 variants
        base_model.load_state_dict(fp16_state, strict=True)
        _score("FP16_TabICLv2", clf.predict_proba(X_te))

        apply_ptq(base_model, fp16_state, "ALL", "w4")
        _score("PTQ_ALL_W4", clf.predict_proba(X_te))

        apply_ptq(base_model, fp16_state, "ALL", "w1.58_pc")
        _score("PTQ_ALL_W1.58", clf.predict_proba(X_te))

        apply_ptq(base_model, fp16_state, "ICL_CORE", "w1.58_pc")
        _score("PTQ_ICL_W1.58", clf.predict_proba(X_te))

        if bittab_state is not None:
            res_l = base_model.load_state_dict(bittab_state, strict=False)
            assert len(res_l.missing_keys) == 0, f"Missing keys: {res_l.missing_keys}"
            _score("BitTabICL_W1.58A8", clf.predict_proba(X_te))

        # GBDTs
        X_tr_g, X_te_g = preprocess_for_gbdt(X_tr, X_te)
        lgb = LGBMClassifier(n_estimators=300, learning_rate=0.05, random_state=42, verbosity=-1, n_jobs=4)
        lgb.fit(X_tr_g, y_tr)
        _score("LightGBM", lgb.predict_proba(X_te_g))

        cb = CatBoostClassifier(iterations=400, learning_rate=0.05, random_seed=42, verbose=0, thread_count=4)
        cb.fit(X_tr_g, y_tr)
        _score("CatBoost", cb.predict_proba(X_te_g))

        bt_auc = per_ds[name].get("BitTabICL_W1.58A8", {}).get("auc", float("nan"))
        print(
            f"  {name:30s} | FP16={per_ds[name]['FP16_TabICLv2']['auc']:.4f} | PTQ1.58={per_ds[name]['PTQ_ICL_W1.58']['auc']:.4f} | BitTabICL={bt_auc:.4f} | LGB={per_ds[name]['LightGBM']['auc']:.4f} | CB={per_ds[name]['CatBoost']['auc']:.4f}",
            flush=True,
        )

    summary = {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in agg.items()}
    print("\n=== [Track B] Classification Aggregate Summary ===")
    print(f"{'Method':20s} | {'AUC ↑':7s} | {'Acc ↑':7s} | {'LogLoss ↓':9s} | {'ECE ↓':7s}")
    print("-" * 62)
    for m in methods:
        s = summary[m]
        print(f"{m:20s} | {s['auc']:.4f}  | {s['acc']:.4f}  | {s['logloss']:.4f}    | {s['ece']:.4f}")
    return {"summary": summary, "per_dataset": per_ds}


def eval_reg_suite(max_rows: int = 4000):
    reg_files = sorted((BENCH_DIR / "openml_reg").glob("*.pkl"))
    if not reg_files:
        print("[Track B] No cached regression datasets found.")
        return {}

    loader = TabICLRegressor(device="cuda", n_estimators=8, random_state=42)
    loader._load_model()
    base_model = loader.model_.to("cuda").eval()
    fp16_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    bittab_ckpt = CKPT_DIR / "bittabicl_reg_w158a8.pt"
    bittab_state = torch.load(bittab_ckpt, map_location="cuda", weights_only=False)["state_dict"] if bittab_ckpt.exists() else None

    methods = ["FP16_TabICLv2", "PTQ_ALL_W4", "PTQ_ICL_W4", "PTQ_ICL_W1.58"]
    if bittab_state is not None:
        methods.append("BitTabICL_Reg_W1.58A8")
    methods += ["LightGBM", "CatBoost"]

    per_ds = {}
    agg = {m: {"nrmse": []} for m in methods}
    print(f"\n=== [Track B] Evaluating {len(reg_files)} Real OpenML/TabArena Regression Datasets ===", flush=True)

    for fp in reg_files:
        data = pickle.load(open(fp, "rb"))
        name = data["name"]
        X_df = data["X"] if isinstance(data["X"], pd.DataFrame) else pd.DataFrame(data["X"])
        y = pd.to_numeric(pd.Series(data["y"]), errors="coerce").to_numpy(dtype=np.float32)
        valid = np.isfinite(y)
        X_df, y = X_df.iloc[valid].reset_index(drop=True), y[valid]
        if len(y) > max_rows:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(y), size=max_rows, replace=False)
            X_df = X_df.iloc[idx].reset_index(drop=True)
            y = y[idx]

        kf = KFold(n_splits=3, shuffle=True, random_state=42)
        tr_idx, te_idx = next(kf.split(X_df))
        X_tr, X_te = X_df.iloc[tr_idx], X_df.iloc[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        y_std = float(np.std(y_tr) + 1e-8)

        reg = TabICLRegressor(device="cuda", n_estimators=8, random_state=42)
        reg.model_ = base_model
        reg._load_model = lambda: None
        reg.fit(X_tr, y_tr)

        per_ds[name] = {}

        def _score(m_name: str, pred: np.ndarray):
            nrmse = float(root_mean_squared_error(y_te, pred) / y_std)
            per_ds[name][m_name] = {"nrmse": nrmse}
            agg[m_name]["nrmse"].append(nrmse)

        base_model.load_state_dict(fp16_state, strict=True)
        _score("FP16_TabICLv2", reg.predict(X_te))

        apply_ptq(base_model, fp16_state, "ALL", "w4")
        _score("PTQ_ALL_W4", reg.predict(X_te))

        apply_ptq(base_model, fp16_state, "ICL_CORE", "w4")
        _score("PTQ_ICL_W4", reg.predict(X_te))

        apply_ptq(base_model, fp16_state, "ICL_CORE", "w1.58_pc")
        _score("PTQ_ICL_W1.58", reg.predict(X_te))

        if bittab_state is not None:
            res_l = base_model.load_state_dict(bittab_state, strict=False)
            assert len(res_l.missing_keys) == 0, f"Missing keys: {res_l.missing_keys}"
            _score("BitTabICL_Reg_W1.58A8", reg.predict(X_te))

        X_tr_g, X_te_g = preprocess_for_gbdt(X_tr, X_te)
        lgb = LGBMRegressor(n_estimators=300, learning_rate=0.05, random_state=42, verbosity=-1, n_jobs=4)
        lgb.fit(X_tr_g, y_tr)
        _score("LightGBM", lgb.predict(X_te_g))

        cb = CatBoostRegressor(iterations=400, learning_rate=0.05, random_seed=42, verbose=0, thread_count=4)
        cb.fit(X_tr_g, y_tr)
        _score("CatBoost", cb.predict(X_te_g))

        bt_r = per_ds[name].get("BitTabICL_Reg_W1.58A8", {}).get("nrmse", float("nan"))
        print(
            f"  {name:30s} | FP16={per_ds[name]['FP16_TabICLv2']['nrmse']:.4f} | ALL_W4={per_ds[name]['PTQ_ALL_W4']['nrmse']:.4f} | PTQ1.58={per_ds[name]['PTQ_ICL_W1.58']['nrmse']:.4f} | BitTabICL={bt_r:.4f} | CB={per_ds[name]['CatBoost']['nrmse']:.4f}",
            flush=True,
        )

    summary = {m: {"nrmse": float(np.mean(d["nrmse"]))} for m, d in agg.items()}
    print("\n=== [Track B] Regression Aggregate Summary (NRMSE ↓) ===")
    for m in methods:
        print(f"  {m:22s} | NRMSE={summary[m]['nrmse']:.4f}")
    return {"summary": summary, "per_dataset": per_ds}


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = {
        "classification": eval_cls_suite(),
        "regression": eval_reg_suite(),
    }
    out_file = OUT_DIR / "track_b_real_benchmarks.json"
    out_file.write_text(json.dumps(res, indent=2))
    print(f"\nSaved Track B results -> {out_file}")


if __name__ == "__main__":
    main()
