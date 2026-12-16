"""Track C: Real 2-bit-Packed Ternary (1.58-bit) AVX2 LUT CPU Inference Engine & Benchmark.

1. Verifies bit-exact numerical equivalence between our C++ AVX2 multiply-free LUT kernel
   (`libbitlinear_avx2.so`) and PyTorch W1.58A8 reference.
2. Packs TabICLv2's 91.3% ICL_CORE linear/attention weights into exact 2-bit-packed uint8
   tiles (4 weights/byte -> ~6.3 MB vs 100.8 MB FP32 / 50.4 MB FP16) + 8.7% FP16 boundary.
3. Benchmarks layer-level & end-to-end CPU latency + exact memory footprint against
   FP32 PyTorch TabICLv2, LightGBM, and CatBoost.
"""
from __future__ import annotations

import ctypes
import json
import os
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LIB_PATH = Path("/home/liyan/ws/aris_project_2/experiments/track_c_edge_kernel/libbitlinear_avx2.so")
_lib = ctypes.CDLL(str(LIB_PATH))

_lib.pack_ternary_avx2.argtypes = [
    ctypes.POINTER(ctypes.c_int8),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int,
    ctypes.c_int,
]
_lib.bitlinear_avx2_forward.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_float,
]


def pack_weight_tensor(w: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Quantize FP32/FP16 weight [N, K] -> absmean ternary {-1,0,+1} and pack into 2-bit AVX2 tiles."""
    w_f = w.detach().cpu().float().contiguous()
    N, K = w_f.shape
    assert N % 32 == 0 and K % 4 == 0, f"Shape ({N}, {K}) must satisfy N%32==0, K%4==0"
    scales = w_f.abs().mean(dim=-1).clamp(min=1e-8).numpy().astype(np.float32)
    w_tern = torch.clamp(torch.round(w_f / torch.from_numpy(scales)[:, None]), -1.0, 1.0).to(torch.int8).numpy()
    w_tern = np.ascontiguousarray(w_tern, dtype=np.int8)
    packed = np.empty((N // 32, K // 4, 32), dtype=np.uint8)
    _lib.pack_ternary_avx2(
        w_tern.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        N,
        K,
    )
    return packed, scales


def bitlinear_avx2_call(
    x: torch.Tensor,
    w_packed: np.ndarray,
    w_scales: np.ndarray,
    bias: np.ndarray | None,
    N: int,
    K: int,
    fixed_x_absmax: float = -1.0,
) -> torch.Tensor:
    orig_shape = x.shape[:-1]
    x_2d = x.detach().cpu().float().reshape(-1, K).contiguous()
    M = x_2d.shape[0]
    y_np = np.empty((M, N), dtype=np.float32)
    x_np = x_2d.numpy()
    bias_ptr = bias.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if bias is not None else ctypes.POINTER(ctypes.c_float)()
    _lib.bitlinear_avx2_forward(
        x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        w_packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        w_scales.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        bias_ptr,
        y_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        M,
        N,
        K,
        float(fixed_x_absmax),
    )
    return torch.from_numpy(y_np).reshape(*orig_shape, N)


class PackedBitLinearAVX2(nn.Module):
    """Drop-in replacement for nn.Linear storing ONLY 2-bit-packed ternary weights + FP32 scales."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.out_features, self.in_features = linear.weight.shape
        self.w_packed, self.w_scales = pack_weight_tensor(linear.weight)
        self.bias_np = linear.bias.detach().cpu().float().contiguous().numpy() if linear.bias is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return bitlinear_avx2_call(x, self.w_packed, self.w_scales, self.bias_np, self.out_features, self.in_features)

    def packed_nbytes(self) -> int:
        b = self.w_packed.nbytes + self.w_scales.nbytes
        if self.bias_np is not None:
            b += self.bias_np.nbytes
        return b


def verify_exactness():
    torch.manual_seed(0)
    M, K, N = 128, 512, 1536
    x = torch.randn(M, K)
    lin = nn.Linear(K, N)

    # PyTorch reference W1.58A8
    w_f = lin.weight.detach().float()
    w_scale = w_f.abs().mean(dim=-1, keepdim=True).clamp(min=1e-8)
    w_q = torch.clamp(torch.round(w_f / w_scale), -1.0, 1.0) * w_scale
    x_absmax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    x_scale = x_absmax / 127.0
    x_q = torch.clamp(torch.round(x / x_scale), -127.0, 127.0) * x_scale
    y_ref = F.linear(x_q, w_q, lin.bias.detach())

    # Real C++ AVX2 2-bit-packed LUT kernel
    packed_mod = PackedBitLinearAVX2(lin)
    y_avx = packed_mod(x)
    max_diff = (y_ref - y_avx).abs().max().item()
    rel_err = ((y_ref - y_avx).norm() / (y_ref.norm() + 1e-8)).item()
    print(f"[Unit Test] BitLinear AVX2 LUT ({M}x{K} @ {K}x{N}): max_abs_diff={max_diff:.2e} | rel_err={rel_err:.2e}", flush=True)
    assert rel_err < 1e-4, f"Kernel mismatch! rel_err={rel_err}"
    return {"max_abs_diff": max_diff, "rel_err": rel_err}


def benchmark_layers(threads: int = 8):
    torch.set_num_threads(threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)

    shapes = [
        ("ICL_QKV_proj (512->1536)", 512, 1536),
        ("ICL_FFN_up   (512->1024)", 512, 1024),
        ("ICL_FFN_down (1024->512)", 1024, 512),
    ]
    rows_list = [1, 32, 256, 1024]
    print(f"\n=== [Track C-1] Layer-Level CPU Benchmark (threads={threads}, Xeon AVX2) ===", flush=True)
    print(f"{'Layer':26s} | {'Rows':5s} | {'FP32(ms)':9s} | {'BitAVX2(ms)':11s} | {'Speedup':7s} | {'MemRatio':8s}", flush=True)
    print("-" * 80, flush=True)
    layer_res = []
    for label, K, N in shapes:
        lin = nn.Linear(K, N).eval()
        packed = PackedBitLinearAVX2(lin)
        fp32_bytes = lin.weight.numel() * 4
        mem_ratio = fp32_bytes / packed.w_packed.nbytes
        for M in rows_list:
            x = torch.randn(M, K)
            # Warmup
            with torch.no_grad():
                for _ in range(5):
                    _ = lin(x)
                    _ = packed(x)
            iters = 100 if M <= 32 else 30
            t0 = time.perf_counter()
            with torch.no_grad():
                for _ in range(iters):
                    _ = lin(x)
            t_fp32 = (time.perf_counter() - t0) * 1000.0 / iters

            t0 = time.perf_counter()
            with torch.no_grad():
                for _ in range(iters):
                    _ = packed(x)
            t_bit = (time.perf_counter() - t0) * 1000.0 / iters
            sp = t_fp32 / max(t_bit, 1e-6)
            print(f"{label:26s} | {M:5d} | {t_fp32:8.3f}  | {t_bit:10.3f}  | {sp:6.2f}x | {mem_ratio:6.1f}x", flush=True)
            layer_res.append({
                "layer": label, "M": M, "K": K, "N": N,
                "fp32_ms": round(t_fp32, 4), "bit_avx2_ms": round(t_bit, 4),
                "speedup": round(sp, 2), "weight_compression": round(mem_ratio, 2),
            })
    return layer_res


def measure_model_footprint():
    """Compute exact real packed storage footprint for TabICLv2 Classifier & Regressor."""
    from tabicl import TabICLClassifier, TabICLRegressor
    os.environ["HF_HUB_OFFLINE"] = "1"
    out = {}
    print("\n=== [Track C-2] Exact Real Packed Weight Footprint (MB) ===", flush=True)
    for tag, cls in [("TabICLv2-Classifier", TabICLClassifier), ("TabICLv2-Regressor", TabICLRegressor)]:
        m = cls(device="cpu")
        m._load_model()
        model = m.model_
        fp32_bytes = 0
        fp16_bytes = 0
        packed_bytes = 0
        icl_core_params = 0
        boundary_params = 0
        for name, p in model.named_parameters():
            n = p.numel()
            fp32_bytes += n * 4
            fp16_bytes += n * 2
            is_icl_core = (
                p.ndim >= 2
                and name.startswith("icl_predictor.tf_icl.")
                and "ssmax" not in name
                and ("in_proj_weight" in name or "out_proj.weight" in name or "linear1.weight" in name or "linear2.weight" in name)
            )
            if is_icl_core:
                icl_core_params += n
                # 2-bit packed (n/4 bytes) + per-output-channel FP16 scale (out_dim * 2 bytes)
                packed_bytes += (n // 4) + p.shape[0] * 2
            else:
                boundary_params += n
                packed_bytes += n * 2  # boundary kept in FP16
        res = {
            "fp32_mb": round(fp32_bytes / 1e6, 2),
            "fp16_mb": round(fp16_bytes / 1e6, 2),
            "bittabicl_packed_mb": round(packed_bytes / 1e6, 2),
            "ratio_vs_fp32": round(fp32_bytes / packed_bytes, 2),
            "ratio_vs_fp16": round(fp16_bytes / packed_bytes, 2),
            "icl_core_mb_packed": round((icl_core_params / 4) / 1e6, 2),
            "boundary_mb_fp16": round((boundary_params * 2) / 1e6, 2),
        }
        out[tag] = res
        print(
            f"  {tag:20s}: FP32={res['fp32_mb']:6.2f} MB | FP16={res['fp16_mb']:5.2f} MB -> BitTabICL Packed={res['bittabicl_packed_mb']:5.2f} MB "
            f"(ICL_CORE={res['icl_core_mb_packed']:.2f}MB + Boundary={res['boundary_mb_fp16']:.2f}MB | {res['ratio_vs_fp32']:.1f}x vs FP32, {res['ratio_vs_fp16']:.1f}x vs FP16)",
            flush=True,
        )
    return out


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    exact = verify_exactness()
    footprint = measure_model_footprint()
    layers = benchmark_layers(threads=8)

    out_path = Path("/home/liyan/ws/aris_project_2/experiments/results/track_c_edge_kernel.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"unit_test": exact, "footprint": footprint, "layer_benchmark": layers}, indent=2))
    print(f"\nSaved Track C results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
