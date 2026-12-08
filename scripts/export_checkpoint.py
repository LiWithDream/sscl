#!/usr/bin/env python3
"""Export a standalone EVA02-CLIP checkpoint from an SSCL training checkpoint."""

from __future__ import annotations

import argparse
import os
import torch


def clean_sd(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        nk = k[7:] if k.startswith("module.") else k
        if torch.is_tensor(v):
            out[nk] = v
    return out


def export_blend(raw_ckpt_path: str, base_ckpt_path: str, alpha: float, out_path: str) -> None:
    raw = torch.load(raw_ckpt_path, map_location="cpu", weights_only=False)
    base = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
    base_sd = clean_sd(base.get("state_dict", base.get("module", base)))
    stu_sd = clean_sd(raw.get("student_state_dict", raw.get("state_dict", raw)))

    blended = {}
    for k, sv in stu_sd.items():
        if k.startswith("visual.") and k in base_sd and sv.is_floating_point() and sv.shape == base_sd[k].shape:
            val = alpha * sv.float() + (1.0 - alpha) * base_sd[k].float()
            blended[k] = val.to(dtype=torch.float16)
        elif sv.is_floating_point():
            blended[k] = sv.to(dtype=torch.float16)
        else:
            blended[k] = sv

    for k, bv in base_sd.items():
        if k not in blended:
            blended[k] = bv.to(dtype=torch.float16) if bv.is_floating_point() else bv

    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    tmp_path = out_path + ".tmp"
    torch.save(blended, tmp_path)
    os.replace(tmp_path, out_path)
    print(f"[Export] Saved {out_path} (alpha={alpha:.2f})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export a standalone EVA02-CLIP checkpoint for downstream evaluation.")
    ap.add_argument("--ckpt", default="", help="Path to SSCL training checkpoint (e.g. runs/sscl_vitb16/checkpoints/epoch_6.pt)")
    ap.add_argument("--exp-dir", default="", help="Experiment directory containing checkpoints/epoch_<epoch>.pt")
    ap.add_argument("--epoch", type=int, default=6, help="Epoch number when resolving --ckpt from --exp-dir")
    ap.add_argument("--base-ckpt", required=True, help="Path to base pretrained EVA02-CLIP checkpoint")
    ap.add_argument("--out", required=True, help="Output path for the exported checkpoint (.pt)")
    ap.add_argument("--alpha", type=float, default=0.9, help="Weight interpolation factor with the base encoder (default: 0.9)")
    args = ap.parse_args()

    ckpt_path = args.ckpt
    if not ckpt_path:
        if not args.exp_dir:
            ap.error("Provide either --ckpt or --exp-dir")
        ckpt_path = os.path.join(args.exp_dir, "checkpoints", f"epoch_{args.epoch}.pt")

    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    export_blend(ckpt_path, args.base_ckpt, args.alpha, args.out)


if __name__ == "__main__":
    main()
