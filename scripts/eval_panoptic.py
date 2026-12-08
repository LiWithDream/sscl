#!/usr/bin/env python3
"""Distributed COCO-Panoptic open-vocabulary region classification evaluation."""

from __future__ import annotations

import argparse
import json
import os

import torch
from open_clip import create_model, create_model_and_transforms
from training.data import get_data
from training.distributed import init_distributed_device, is_master
from training.params import parse_args
from training.zero_shot import zero_shot_eval


def _strip_rope_buffers(sd: dict) -> dict:
    return {k: v for k, v in sd.items() if "rope.freqs_" not in k}


def _clean_sd(sd: dict) -> dict:
    return {k.replace("module.", "", 1): v for k, v in _strip_rope_buffers(sd).items() if torch.is_tensor(v)}


def _blend_sd(sd_a: dict, sd_b: dict, alpha: float) -> dict:
    out = {}
    for k, va in sd_a.items():
        vb = sd_b.get(k)
        if vb is not None and torch.is_tensor(va) and va.is_floating_point() and va.shape == vb.shape:
            out[k] = (alpha * va.float() + (1.0 - alpha) * vb.float()).to(dtype=va.dtype)
        else:
            out[k] = va
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an SSCL checkpoint on COCO-Panoptic region classification.")
    parser.add_argument("--ckpt", required=True, help="Exported SSCL checkpoint (.pt) or raw training checkpoint (epoch_N.pt)")
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Optional interpolation factor with base weights (use 1.0 for already-exported checkpoints)",
    )
    parser.add_argument("--out-json", default="", help="Optional JSON path to save evaluation metrics")
    known, rest = parser.parse_known_args()

    args = parse_args(rest)
    device = init_distributed_device(args)
    args.save_logs = False

    eval_model = create_model(
        args.model,
        args.pretrained,
        device=device,
        precision=args.precision,
        output_dict=True,
        cache_dir=args.cache_dir,
    ).to(device)
    base_sd = _clean_sd(eval_model.state_dict())

    _, _, preprocess_val = create_model_and_transforms(
        args.model,
        args.pretrained,
        precision=args.precision,
        device="cpu",
        output_dict=True,
        cache_dir=args.cache_dir,
    )
    args.zeroshot_frequency = 1
    data = get_data(args, (preprocess_val, preprocess_val), epoch=0)

    ckpt = None
    ws = getattr(args, "world_size", 1)
    for r in range(ws):
        if getattr(args, "rank", 0) == r:
            ckpt = torch.load(known.ckpt, map_location="cpu", weights_only=False)
        if getattr(args, "distributed", False):
            torch.distributed.barrier()

    epoch = int(ckpt.get("epoch", 0)) if isinstance(ckpt, dict) else 0
    if isinstance(ckpt, dict) and ("student_state_dict" in ckpt or "state_dict" in ckpt):
        raw_sd = ckpt.get("student_state_dict", ckpt["state_dict"])
    else:
        raw_sd = ckpt
    target_sd = _clean_sd(raw_sd)
    del ckpt

    if known.alpha < 1.0:
        target_sd = _blend_sd(target_sd, base_sd, known.alpha)

    eval_model.load_state_dict(target_sd, strict=False)
    metrics = zero_shot_eval(eval_model, data, epoch, args)

    if is_master(args) and metrics:
        boxes = float(metrics.get("rois.thing.macc1", 0.0)) * 100.0
        thing = float(metrics.get("maskpool.thing.macc1", 0.0)) * 100.0
        stuff = float(metrics.get("maskpool.stuff.macc1", 0.0)) * 100.0
        macro = (boxes + thing + stuff) / 3.0
        record = {
            "ckpt": known.ckpt,
            "alpha": known.alpha,
            "boxes_top1": boxes,
            "thing_top1": thing,
            "stuff_top1": stuff,
            "macro_top1": macro,
            "boxes_top5": float(metrics.get("rois.thing.macc5", 0.0)) * 100.0,
            "thing_top5": float(metrics.get("maskpool.thing.macc5", 0.0)) * 100.0,
            "stuff_top5": float(metrics.get("maskpool.stuff.macc5", 0.0)) * 100.0,
        }
        print(
            f"[COCO-Panoptic] Boxes={boxes:.2f} | Thing={thing:.2f} | Stuff={stuff:.2f} | Macro={macro:.2f}",
            flush=True,
        )
        if known.out_json:
            os.makedirs(os.path.dirname(os.path.abspath(known.out_json)), exist_ok=True)
            with open(known.out_json, "w", encoding="utf-8") as f:
                json.dump(record, f, indent=2)

    if getattr(args, "distributed", False) and torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
