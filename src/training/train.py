"""Clean training and evaluation loops for SSCL."""

import json
import logging
import math
import os
import time

import torch
import torch.distributed as dist

from .distributed import is_master
from .precision import get_autocast
from .zero_shot import zero_shot_eval


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


def backward(total_loss, scaler):
    if scaler is not None:
        scaler.scale(total_loss).backward()
    else:
        total_loss.backward()


def format_time(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours}h {minutes}m {secs}s"


@torch.no_grad()
def student_teacher_ensemble(student, teacher, alpha=0.7):
    target_state_dict = {}
    for k, v in student.items():
        target_state_dict[k] = v * alpha + teacher[k] * (1.0 - alpha)
    return target_state_dict


@torch.no_grad()
def sync_manual_gradients(model, args, cap_mb=25):
    """Explicit bucketed all-reduce for unwrapped models calling custom encode_* methods."""
    if not getattr(args, "distributed", False) or not getattr(args, "manual_grad_sync", False):
        return
    world_size = float(args.world_size)
    if world_size <= 1:
        return
    raw_model = model.module if hasattr(model, "module") else model
    grads = [
        p.grad
        for p in raw_model.parameters()
        if p.requires_grad and p.grad is not None
    ]
    if not grads:
        return

    cap_bytes = int(cap_mb * 1024 * 1024)

    def _flush(bucket):
        if not bucket:
            return
        flat = torch._utils._flatten_dense_tensors(bucket)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.div_(world_size)
        for g, synced in zip(bucket, torch._utils._unflatten_dense_tensors(flat, bucket)):
            g.copy_(synced)

    bucket = []
    bucket_bytes = 0
    bucket_key = None
    for g in grads:
        key = (g.device, g.dtype)
        nbytes = g.numel() * g.element_size()
        if bucket and (key != bucket_key or bucket_bytes + nbytes > cap_bytes):
            _flush(bucket)
            bucket = []
            bucket_bytes = 0
        bucket.append(g)
        bucket_bytes += nbytes
        bucket_key = key
    _flush(bucket)


@torch.no_grad()
def _reduce_log_scalar(value, args):
    if not torch.is_tensor(value):
        value = torch.tensor(float(value), device=args.device)
    if not getattr(args, "distributed", False):
        return value.detach().float()
    reduced = value.detach().float().clone()
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    reduced.div_(float(args.world_size))
    return reduced


def train_one_epoch(model, teacher_model, vfm_model, method, data, epoch, optimizer, scaler, scheduler, writer, args):
    autocast = get_autocast(args.precision)
    model.train()
    data["train"].set_epoch(epoch)
    dataloader = data["train"].dataloader
    num_batches_per_epoch = dataloader.num_batches // args.accum_freq
    debug_limit = int(getattr(args, "max_train_steps_per_epoch", 0))
    if debug_limit > 0:
        num_batches_per_epoch = min(num_batches_per_epoch, debug_limit)

    sample_digits = math.ceil(math.log(dataloader.num_samples + 1, 10))
    losses_m = {}
    batch_time_m = AverageMeter()
    data_time_m = AverageMeter()
    end = time.time()
    epoch_start_time = time.time()

    scheduler_steps_per_epoch = int(getattr(args, "scheduler_steps_per_epoch", num_batches_per_epoch))
    for i, batch in enumerate(dataloader):
        i_accum = i // args.accum_freq
        if i_accum >= num_batches_per_epoch:
            break
        step = scheduler_steps_per_epoch * epoch + i_accum
        args.step = step
        args.current_train_progress = float(epoch) + float(i_accum) / float(max(scheduler_steps_per_epoch, 1))
        if not args.skip_scheduler and scheduler is not None:
            scheduler(step)

        data_time_m.update(time.time() - end)
        optimizer.zero_grad()
        args.is_log_step = (i_accum % args.log_every_n_steps == 0) or ((i_accum + 1) == num_batches_per_epoch)

        with autocast():
            losses, batch_size = method(batch, model, teacher_model, vfm_model, args)
            optim_losses = [
                val
                for key, val in losses.items()
                if not key.startswith("diag_") and torch.is_tensor(val) and val.requires_grad
            ]
            total_loss = sum(optim_losses)
            losses["loss"] = total_loss

        backward(total_loss, scaler)
        sync_manual_gradients(model, args)

        prev_scale = scaler.get_scale() if scaler is not None else None
        if scaler is not None:
            if args.grad_clip_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm, norm_type=2.0)
            scaler.step(optimizer)
            scaler.update()
            step_applied = scaler.get_scale() >= prev_scale
        else:
            if args.grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm, norm_type=2.0)
            optimizer.step()
            step_applied = True

        if step_applied and hasattr(method, "update_ema"):
            method.update_ema(model, args)

        batch_time_m.update(time.time() - end)
        end = time.time()
        batch_count = i_accum + 1

        is_log_step = (i_accum % args.log_every_n_steps == 0) or (batch_count == num_batches_per_epoch)
        if is_log_step:
            reduced = {
                k: _reduce_log_scalar(v, args)
                for k, v in losses.items()
                if not k.startswith("_")
            }
            if is_master(args):
                elapsed = time.time() - epoch_start_time
                eta = format_time((elapsed / batch_count) * (num_batches_per_epoch - batch_count))
                num_samples = batch_count * batch_size * args.accum_freq * args.world_size
                samples_per_epoch = min(
                    dataloader.num_samples,
                    num_batches_per_epoch * batch_size * args.accum_freq * args.world_size,
                )
                pct = 100.0 * batch_count / max(num_batches_per_epoch, 1)
                for key, val in reduced.items():
                    if key not in losses_m:
                        losses_m[key] = AverageMeter()
                    losses_m[key].update(val.item(), batch_size * args.world_size)
                loss_log = " ".join(
                    f"{k}: {m.val:#.5g} ({m.avg:#.5g})" for k, m in losses_m.items()
                )
                logging.info(
                    f"Train Epoch: {epoch} [{num_samples:>{sample_digits}}/{samples_per_epoch} ({pct:.0f}%)] "
                    f"ETA: {eta} Data(t): {data_time_m.avg:.3f} Batch(t): {batch_time_m.avg:.3f} "
                    f"LR: {optimizer.param_groups[0]['lr']:.6f} {loss_log}"
                )
                batch_time_m.reset()
                data_time_m.reset()


def evaluate(model, data, epoch, args, tag="ensemble", results_filename="results.json"):
    model.eval()
    zero_shot_metrics = zero_shot_eval(model, data, epoch, args)
    if not is_master(args) or not zero_shot_metrics:
        return {}

    boxes = 100.0 * float(zero_shot_metrics.get("rois.thing.macc1", 0.0))
    thing = 100.0 * float(zero_shot_metrics.get("maskpool.thing.macc1", 0.0))
    stuff = 100.0 * float(zero_shot_metrics.get("maskpool.stuff.macc1", 0.0))
    macro = (boxes + thing + stuff) / 3.0

    record = dict(zero_shot_metrics)
    record["epoch"] = int(epoch)
    record["eval_tag"] = str(tag)
    record["summary_boxes_acc1"] = boxes
    record["summary_thing_acc1"] = thing
    record["summary_stuff_acc1"] = stuff
    record["summary_macro_acc1"] = macro

    logging.info(
        f"[Eval Epoch {epoch} | {tag}] Boxes Acc@1: {boxes:.2f} | "
        f"Thing Acc@1: {thing:.2f} | Stuff Acc@1: {stuff:.2f} | Macro: {macro:.2f}"
    )

    if getattr(args, "save_logs", False) and getattr(args, "checkpoint_path", None):
        out_file = os.path.join(args.checkpoint_path, results_filename)
        with open(out_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    return record
