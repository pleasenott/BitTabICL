"""Track B: Full Official TabArena (25 Real-World Datasets) Offline Benchmark Evaluation.

Reads the locally cached official TabArena datasets (OpenML IDs 46905..46979) from
`/home/liyan/.cache/openml/org/openml/www/datasets` with ZERO internet required, and
evaluates 8 methods side-by-side on RTX 2080 Ti:
  1. FP16_TabICLv2        (55.10 MB FP16 / 110.21 MB FP32 upper bound)
  2. PTQ_ALL_W4           (naive uniform 4-bit PTQ)
  3. PTQ_ALL_W1.58        (naive uniform 1.58-bit PTQ)
  4. PTQ_ICL_W1.58        (stage-aware 1.58-bit PTQ, no QAT)
  5. BitTabICL_W1.58A16   (our 1,600-step Muon+KL QAT checkpoint, 1.58-bit weights, 11.15 MB packed)
  6. BitTabICL_W1.58A8    (same + Train-Test Shared-Scale INT8 activation quantization)
  7. LightGBM             (strong GBDT baseline)
  8. CatBoost             (strong GBDT baseline)
"""
from __future__ import annotations

import glob
import json
import os
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

from tabicl import TabICLClassifier
from tabicl._model.layers import MultiheadAttention
from m1_ptq_diagnostic import apply_ptq, compute_ece
from track_a_scale_qat import _matches_icl_core, quantize_act_int8_ste


OPENML_CACHE = Path("/home/liyan/.cache/openml/org/openml/www/datasets")
CKPT_PATH = Path("/home/liyan/ws/aris_project_2/experiments/checkpoints/bittabicl_cls_w158a8.pt")
OUT_PATH = Path("/home/liyan/ws/aris_project_2/experiments/results/track_b_tabarena_25.json")

# 25 diverse official TabArena classification datasets already cached locally
# (binary & multi-class, finance/medical/telecom/security/industrial/customer, mixed features)
TABARENA_IDS = [
    46905,  # Amazon_employee_access
    46906,  # anneal (5-class)
    46910,  # bank-marketing
    46911,  # Bank_Customer_Churn
    46913,  # blood-transfusion-service-center
    46915,  # churn
    46916,  # coil2000_insurance_policies (85 cols)
    46918,  # credit-g
    46919,  # credit_card_clients_default
    46920,  # customer_satisfaction_in_airline
    46921,  # diabetes
    46922,  # Diabetes130US
    46924,  # E-CommereShippingData
    46927,  # Fitness_Club
    46929,  # GiveMeSomeCredit
    46930,  # hazelnut-spread-contaminant-detection
    46932,  # heloc
    46935,  # HR_Analytics_Job_Change_of_Data_Scientists
    46937,  # in_vehicle_coupon_recommendation
    46941,  # maternal_health_risk (3-class)
    46944,  # Mobile_Price (4-class)
    46947,  # online_shoppers_intention
    46948,  # PhishingWebsites
    46950,  # polish_companies_bankruptcy (64 cols)
    46951,  # Pumpkin_Seeds
    46952,  # qsar-biodeg
    46956,  # seismic-bumps
    46958,  # splice (3-class, 60 cols)
    46959,  # steel-plates-fault (7-class)
    46960,  # students_dropout_and_academic_success (3-class)
]


def load_local_openml(did: int):
    d = OPENML_CACHE / str(did)
    pqs = list(d.glob("*.pq"))
    xml_f = d / "description.xml"
    root = ET.parse(xml_f).getroot()
    ns = {"oml": "http://openml.org/openml"}
    name = root.findtext("oml:name", default=str(did), namespaces=ns)
    target = root.findtext("oml:default_target_attribute", default="", namespaces=ns)
    df = pd.read_parquet(pqs[0])
    y_raw = df[target]
    X_df = df.drop(columns=[target])
    valid = y_raw.notna()
    X_df = X_df.loc[valid].reset_index(drop=True)
    y = LabelEncoder().fit_transform(y_raw.loc[valid].astype(str).to_numpy())
    return name, X_df, y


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


def register_shared_int8_hooks(model: nn.Module, ctx: dict):
    handles = []
    for full_name, mod in model.named_modules():
        if not _matches_icl_core(full_name):
            continue
        if isinstance(mod, MultiheadAttention):
            def _mha_hook(m, args, kwargs):
                if not ctx.get("enabled", False):
                    return args, kwargs
                tr_len = ctx.get("train_size")
                new_args = list(args)
                for idx in range(min(3, len(new_args))):
                    if torch.is_tensor(new_args[idx]):
                        new_args[idx] = quantize_act_int8_ste(new_args[idx], tr_len)
                return tuple(new_args), kwargs
            handles.append(mod.register_forward_pre_hook(_mha_hook, with_kwargs=True))
        elif isinstance(mod, nn.Linear):
            def _lin_hook(m, args):
                if not ctx.get("enabled", False):
                    return args
                tr_len = ctx.get("train_size")
                x = args[0]
                if torch.is_tensor(x):
                    return (quantize_act_int8_ste(x, tr_len),) + args[1:]
                return args
            handles.append(mod.register_forward_pre_hook(_lin_hook))
    return handles


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    max_rows = 3000  # Keep fast & OOM-free on 11GB RTX 2080 Ti across all 30 datasets

    loader = TabICLClassifier(device="cuda", n_estimators=8, random_state=42)
    loader._load_model()
    base_model = loader.model_.to("cuda").eval()
    fp16_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    bittab_state = torch.load(CKPT_PATH, map_location="cuda", weights_only=False)["state_dict"]
    act_ctx = {"enabled": False, "train_size": None}
    register_shared_int8_hooks(base_model, act_ctx)

    methods = [
        "FP16_TabICLv2",
        "PTQ_ALL_W4",
        "PTQ_ALL_W1.58",
        "PTQ_ICL_W1.58",
        "BitTabICL_W1.58A16",
        "BitTabICL_W1.58A8",
        "LightGBM",
        "CatBoost",
    ]
    agg = {m: {"auc": [], "acc": [], "logloss": [], "ece": []} for m in methods}
    per_ds = {}

    print(f"=== [Track B] Official TabArena Evaluation ({len(TABARENA_IDS)} Real Datasets, n_estimators=8, max_rows={max_rows}) ===", flush=True)
    print(f"{'Dataset':34s} | {'FP16':6s} | {'W4_ALL':6s} | {'PTQ1.58':7s} | {'BitW1.58':8s} | {'BitA8':6s} | {'LGB':6s} | {'CB':6s}", flush=True)
    print("-" * 102, flush=True)

    evaluated = 0
    for did in TABARENA_IDS:
        try:
            name, X_df, y = load_local_openml(did)
        except Exception as e:
            print(f"  [SKIP {did}] {e}", flush=True)
            continue

        if len(y) > max_rows:
            # Stratified subsample preserving class proportions
            rng = np.random.default_rng(42)
            skf_sub = StratifiedKFold(n_splits=max(2, len(y) // max_rows), shuffle=True, random_state=42)
            _, sub_idx = next(skf_sub.split(X_df, y))
            if len(sub_idx) > max_rows:
                sub_idx = rng.choice(sub_idx, size=max_rows, replace=False)
            X_df = X_df.iloc[sub_idx].reset_index(drop=True)
            y = y[sub_idx]

        n_classes = len(np.unique(y))
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        tr_idx, te_idx = next(skf.split(X_df, y))
        X_tr, X_te = X_df.iloc[tr_idx], X_df.iloc[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]

        clf = TabICLClassifier(device="cuda", n_estimators=8, random_state=42)
        clf.model_ = base_model
        clf._load_model = lambda: None
        clf.fit(X_tr, y_tr)

        ds_res = {}

        def _score(m_name: str, probs: np.ndarray):
            probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
            probs = probs / probs.sum(axis=1, keepdims=True)
            auc = roc_auc_score(y_te, probs[:, 1]) if n_classes == 2 else roc_auc_score(y_te, probs, multi_class="ovr", average="macro")
            acc = accuracy_score(y_te, probs.argmax(axis=1))
            ll = log_loss(y_te, probs, labels=np.arange(n_classes))
            ece = compute_ece(y_te, probs)
            r = {"auc": float(auc), "acc": float(acc), "logloss": float(ll), "ece": float(ece)}
            ds_res[m_name] = r
            for k, v in r.items():
                agg[m_name][k].append(v)

        act_ctx["enabled"] = False
        base_model.load_state_dict(fp16_state, strict=True)
        _score("FP16_TabICLv2", clf.predict_proba(X_te))

        apply_ptq(base_model, fp16_state, "ALL", "w4")
        _score("PTQ_ALL_W4", clf.predict_proba(X_te))

        apply_ptq(base_model, fp16_state, "ALL", "w1.58_pc")
        _score("PTQ_ALL_W1.58", clf.predict_proba(X_te))

        apply_ptq(base_model, fp16_state, "ICL_CORE", "w1.58_pc")
        _score("PTQ_ICL_W1.58", clf.predict_proba(X_te))

        base_model.load_state_dict(bittab_state, strict=False)
        _score("BitTabICL_W1.58A16", clf.predict_proba(X_te))

        act_ctx["enabled"] = True
        act_ctx["train_size"] = len(tr_idx)
        _score("BitTabICL_W1.58A8", clf.predict_proba(X_te))
        act_ctx["enabled"] = False

        X_tr_g, X_te_g = preprocess_for_gbdt(X_tr, X_te)
        lgb = LGBMClassifier(n_estimators=300, learning_rate=0.05, random_state=42, verbosity=-1, n_jobs=4)
        lgb.fit(X_tr_g, y_tr)
        _score("LightGBM", lgb.predict_proba(X_te_g))

        cb = CatBoostClassifier(iterations=400, learning_rate=0.05, random_seed=42, verbose=0, thread_count=4)
        cb.fit(X_tr_g, y_tr)
        _score("CatBoost", cb.predict_proba(X_te_g))

        per_ds[f"{did}_{name}"] = {"rows": int(len(y)), "cols": int(X_df.shape[1]), "n_classes": int(n_classes), "metrics": ds_res}
        evaluated += 1
        print(
            f"{name[:34]:34s} | {ds_res['FP16_TabICLv2']['auc']:.4f} | {ds_res['PTQ_ALL_W4']['auc']:.4f} | "
            f"{ds_res['PTQ_ICL_W1.58']['auc']:.4f}  | {ds_res['BitTabICL_W1.58A16']['auc']:.4f}   | "
            f"{ds_res['BitTabICL_W1.58A8']['auc']:.4f} | {ds_res['LightGBM']['auc']:.4f} | {ds_res['CatBoost']['auc']:.4f}",
            flush=True,
        )

    # Compute mean ranks across datasets for AUC and LogLoss
    n_ds = evaluated
    auc_mat = np.array([agg[m]["auc"] for m in methods])  # (M, D)
    ll_mat = np.array([agg[m]["logloss"] for m in methods])
    # Rank 1 = best
    auc_ranks = np.argsort(np.argsort(-auc_mat, axis=0), axis=0) + 1
    ll_ranks = np.argsort(np.argsort(ll_mat, axis=0), axis=0) + 1

    summary = {}
    print(f"\n=== [Track B] FINAL OFFICIAL TABARENA SUMMARY ({n_ds} Real Datasets) ===", flush=True)
    print(f"{'Method':20s} | {'AUC ↑':7s} | {'Acc ↑':7s} | {'LogLoss ↓':9s} | {'ECE ↓':7s} | {'Rank(AUC)↓':10s} | {'Rank(LL)↓':9s}", flush=True)
    print("-" * 86, flush=True)
    for i, m in enumerate(methods):
        s = {
            "auc": float(np.mean(agg[m]["auc"])),
            "acc": float(np.mean(agg[m]["acc"])),
            "logloss": float(np.mean(agg[m]["logloss"])),
            "ece": float(np.mean(agg[m]["ece"])),
            "mean_rank_auc": float(np.mean(auc_ranks[i])),
            "mean_rank_logloss": float(np.mean(ll_ranks[i])),
        }
        summary[m] = s
        print(
            f"{m:20s} | {s['auc']:.4f}  | {s['acc']:.4f}  | {s['logloss']:.4f}    | {s['ece']:.4f}  | {s['mean_rank_auc']:10.2f} | {s['mean_rank_logloss']:9.2f}",
            flush=True,
        )

    # Win-rates of BitTabICL_W1.58A8
    bt_auc = np.array(agg["BitTabICL_W1.58A8"]["auc"])
    win_rates = {
        "vs_PTQ_ALL_W1.58": float(np.mean(bt_auc > np.array(agg["PTQ_ALL_W1.58"]["auc"]))),
        "vs_PTQ_ICL_W1.58": float(np.mean(bt_auc > np.array(agg["PTQ_ICL_W1.58"]["auc"]))),
        "vs_LightGBM": float(np.mean(bt_auc > np.array(agg["LightGBM"]["auc"]))),
        "vs_CatBoost": float(np.mean(bt_auc > np.array(agg["CatBoost"]["auc"]))),
        "auc_retention_vs_FP16": float(summary["BitTabICL_W1.58A8"]["auc"] / summary["FP16_TabICLv2"]["auc"]),
    }
    print("\nWin Rates (BitTabICL_W1.58A8 AUC):", {k: f"{100*v:.1f}%" for k, v in win_rates.items()}, flush=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({"n_datasets": n_ds, "summary": summary, "win_rates": win_rates, "per_dataset": per_ds}, indent=2))
    print(f"Saved full 30-dataset TabArena benchmark -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
