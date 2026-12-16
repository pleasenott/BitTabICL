"""Export trained BitTabICL / BitTabICL-Turbo checkpoints into real compact 2-bit-packed artifacts (~9.5-13 MB).

Packs all 1.58-bit ICL_CORE matrices into uint8 (4 weights/byte) + FP16 per-channel scales,
INT8 col/row weights into int8 + FP16 scales, and boundary parameters into FP16, so they can be
shared directly on GitHub Releases or Hugging Face Hub (<15 MB each).
"""
from __future__ import annotations

from pathlib import Path
import torch

CKPT_DIR = Path("/home/liyan/ws/aris_project_2/experiments/checkpoints")
OUT_DIR = Path("/home/liyan/ws/aris_project_2/experiments/packed_checkpoints")


def pack_ternary_2bit(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack FP32/FP16 ternary-quantized matrix [N, K] into uint8 [N, K//4] + FP16 scales [N]."""
    w_f = w.detach().cpu().float()
    scales = w_f.abs().mean(dim=-1, keepdim=True).clamp(min=1e-8)
    t = torch.clamp(torch.round(w_f / scales), -1.0, 1.0).to(torch.int8)
    # 0 -> 0, +1 -> 1, -1 -> 2
    codes = torch.where(t > 0, torch.ones_like(t, dtype=torch.uint8), torch.where(t < 0, torch.full_like(t, 2, dtype=torch.uint8), torch.zeros_like(t, dtype=torch.uint8)))
    N, K = codes.shape
    assert K % 4 == 0
    c4 = codes.reshape(N, K // 4, 4)
    packed = c4[..., 0] | (c4[..., 1] << 2) | (c4[..., 2] << 4) | (c4[..., 3] << 6)
    return packed.contiguous(), scales.squeeze(-1).to(torch.float16).contiguous()


def pack_int8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w_f = w.detach().cpu().float()
    scales = (w_f.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
    q = torch.clamp(torch.round(w_f / scales), -127.0, 127.0).to(torch.int8)
    return q.contiguous(), scales.squeeze(-1).to(torch.float16).contiguous()


def is_icl_core_weight(name: str) -> bool:
    return (
        name.startswith("icl_predictor.tf_icl.")
        and "ssmax" not in name
        and ("in_proj_weight" in name or "out_proj.weight" in name or "linear1.weight" in name or "linear2.weight" in name)
    )


def pack_checkpoint(src: Path, dst: Path, quantize_col_row_int8: bool) -> None:
    raw = torch.load(src, map_location="cpu", weights_only=False)
    sd = raw["state_dict"]
    packed_sd = {}
    for k, v in sd.items():
        if v.ndim >= 2 and is_icl_core_weight(k):
            p, s = pack_ternary_2bit(v)
            packed_sd[k] = {"fmt": "ternary_2bit", "data": p, "scale": s, "shape": tuple(v.shape)}
        elif quantize_col_row_int8 and v.ndim >= 2 and (k.startswith("col_embedder.") or k.startswith("row_interactor.")) and "in_linear" not in k and "ssmax" not in k and "norm" not in k:
            q, s = pack_int8(v)
            packed_sd[k] = {"fmt": "int8", "data": q, "scale": s, "shape": tuple(v.shape)}
        else:
            packed_sd[k] = v.to(torch.float16) if v.is_floating_point() else v

    meta = {k: v for k, v in raw.items() if k != "state_dict"}
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"packed_state_dict": packed_sd, "meta": meta}, dst)
    print(f"  {src.name:30s} ({src.stat().st_size/1e6:6.2f} MB) -> {dst.name:36s} ({dst.stat().st_size/1e6:5.2f} MB)")


def main():
    print("Exporting real 2-bit-packed checkpoints:")
    for fname, cr_int8 in [
        ("bittabicl_cls_w158a8.pt", False),
        ("bittabicl_reg_w158a8.pt", False),
        ("bittabicl_turbo_fast.pt", True),
        ("bittabicl_turbo_ultra.pt", True),
    ]:
        p = CKPT_DIR / fname
        if p.exists():
            pack_checkpoint(p, OUT_DIR / fname.replace(".pt", ".packed.pt"), cr_int8)


if __name__ == "__main__":
    main()
