"""Track B: Download real TabArena / OpenML / BeyondArena datasets locally for offline evaluation.

Run this script ONCE in a terminal with internet access:
    conda activate /home/liyan/ws/aris_project_2/.conda/bittabicl
    pip install xgboost datasets
    python /home/liyan/ws/aris_project_2/experiments/download_benchmarks.py

Saves curated real-world classification & regression datasets (OpenML-CC18 / TabArena +
BeyondArena subsets if Hugging Face datasets is installed) into:
    /home/liyan/ws/aris_project_2/experiments/benchmarks/
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import openml

OUT_DIR = Path("/home/liyan/ws/aris_project_2/experiments/benchmarks")
CLS_DIR = OUT_DIR / "openml_cls"
REG_DIR = OUT_DIR / "openml_reg"
BEYOND_DIR = OUT_DIR / "beyondarena"

# 15 curated diverse real-world TabArena / OpenML-CC18 classification datasets
# spanning binary & multi-class, mixed categorical/numerical, 500 to 20,000 rows
CLS_IDS = [
    31,     # credit-g (1000 x 20, binary, mixed)
    37,     # diabetes (768 x 8, binary)
    44,     # spambase (4601 x 57, binary)
    50,     # tic-tac-toe (958 x 9, binary, categorical)
    151,    # electricity (45312 x 8, temporal-like binary -> subsample/split)
    1067,   # kc1 (2109 x 21, software defect imbalanced binary)
    1464,   # blood-transfusion (748 x 4, binary)
    1480,   # ilpd (583 x 10, medical binary)
    1489,   # phoneme (5404 x 5, binary)
    1494,   # qsar-biodeg (1055 x 41, chemistry binary)
    1497,   # wall-robot-navigation (5456 x 24, 4-class)
    40975,  # car (1728 x 6, 4-class categorical)
    40982,  # steel-plates-fault (1941 x 27, 7-class)
    40983,  # wilt (4839 x 5, heavily imbalanced binary)
    40994,  # climate-model-simulation-crashes (540 x 18, imbalanced binary)
]

# 10 curated real-world OpenML-CTR23 / TabArena regression datasets
REG_IDS = [
    41021,  # moneyball (1232 x 14)
    42225,  # diamonds (53940 x 9, mixed -> subsample/full)
    42563,  # house_prices_nominal (1460 x 79, mixed high-dim)
    44956,  # abalone (4177 x 8)
    44959,  # concrete_compressive_strength (1030 x 8)
    44960,  # energy_efficiency (768 x 8)
    44963,  # cpu_activity (8192 x 21)
    44964,  # airfoil_self_noise (1503 x 5)
    44965,  # kinematics (8192 x 8)
    44971,  # white_wine (4898 x 11)
]


def download_openml_group(ids: list[int], target_dir: Path, task_type: str) -> list[dict]:
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for did in ids:
        try:
            ds = openml.datasets.get_dataset(did)
            X, y, cat_ind, attr_names = ds.get_data(target=ds.default_target_attribute)
            fname = f"{did}_{ds.name.replace('/', '_')}.pkl"
            fpath = target_dir / fname
            with open(fpath, "wb") as f:
                pickle.dump(
                    {
                        "id": did,
                        "name": ds.name,
                        "task_type": task_type,
                        "X": X,
                        "y": y,
                        "categorical_indicator": cat_ind,
                        "attribute_names": attr_names,
                    },
                    f,
                )
            info = {"id": did, "name": ds.name, "rows": int(X.shape[0]), "cols": int(X.shape[1]), "file": fname}
            manifest.append(info)
            print(f"  [OK] {task_type} {did:5d} | {ds.name:34s} | shape={X.shape}")
        except Exception as e:
            print(f"  [SKIP] {task_type} {did}: {e}")
    return manifest


def try_download_beyondarena_meta() -> dict:
    """Optionally download BeyondArena metadata / sample tasks from Hugging Face if `datasets` is installed."""
    BEYOND_DIR.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import list_repo_files, hf_hub_download

        files = list_repo_files("TabArena/BeyondArena", repo_type="dataset")
        meta_files = [f for f in files if f.endswith((".json", ".csv", ".yaml", ".parquet", ".md"))][:15]
        downloaded = []
        for mf in meta_files:
            local = hf_hub_download("TabArena/BeyondArena", filename=mf, repo_type="dataset", local_dir=str(BEYOND_DIR))
            downloaded.append(mf)
            print(f"  [OK] BeyondArena file: {mf} -> {local}")
        return {"status": "ok", "files": downloaded, "total_repo_files": len(files)}
    except Exception as e:
        print(f"  [INFO] BeyondArena HF download skipped ({e}); OpenML benchmarks are ready.")
        return {"status": "skipped", "reason": str(e)}


def main():
    print("=== [1/3] Downloading 15 real TabArena / OpenML Classification datasets ===")
    cls_manifest = download_openml_group(CLS_IDS, CLS_DIR, "classification")

    print("\n=== [2/3] Downloading 10 real TabArena / OpenML Regression datasets ===")
    reg_manifest = download_openml_group(REG_IDS, REG_DIR, "regression")

    print("\n=== [3/3] Fetching BeyondArena (NeurIPS 2026) Hugging Face metadata ===")
    ba_info = try_download_beyondarena_meta()

    summary = {
        "classification": cls_manifest,
        "regression": reg_manifest,
        "beyondarena": ba_info,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDone! Cached {len(cls_manifest)} cls + {len(reg_manifest)} reg datasets in {OUT_DIR}")


if __name__ == "__main__":
    main()
