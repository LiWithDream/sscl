"""Clean entrypoint for SSCL Dense CLIP Adaptation."""

from datetime import datetime
import json
import logging
import os
import random
import sys

import numpy as np
import torch
from torch import optim
from torch.cuda.amp import GradScaler

from open_clip import create_model, create_model_and_transforms, get_tokenizer
from .data import get_data
from .distributed import broadcast_object, init_distributed_device, is_master
from .file_utils import pt_load
from .logger import setup_logging
from .params import parse_args
from .scheduler import const_lr, const_lr_cooldown, cosine_lr
from .sscl_loss import SSCLLoss
from .train import evaluate, student_teacher_ensemble, train_one_epoch
from .utils import build_vfm, freeze_parameters


def random_seed(seed=42, rank=0):
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    random.seed(seed + rank)


@torch.no_grad()
def _broadcast_manual_model_state(model, args):
    if not getattr(args, "distributed", False):
        return
    for p in model.parameters():
        torch.distributed.broadcast(p.data, src=0)
    for b in model.buffers():
        torch.distributed.broadcast(b.data, src=0)


def main(argv):
    args = parse_args(argv)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

    device = init_distributed_device(args)
    is_local_writer = is_master(args, local=args.log_local)

    if args.name is None:
        model_safe = args.model.replace("/", "-")
        date_str = datetime.now().strftime("%Y_%m_%d-%H_%M_%S")
        if args.distributed:
            date_str = broadcast_object(args, date_str)
        args.name = f"{date_str}-{model_safe}-{args.training_method}-lr{args.lr}-b{args.batch_size}"

    logging_enabled = bool(args.logs and args.logs.lower() != "none")
    log_base_path = os.path.join(args.logs, args.name) if logging_enabled else None

    experiment_exists = (
        logging_enabled
        and args.train_data
        and os.path.isdir(log_base_path)
        and any(f != "launcher.log" for f in os.listdir(log_base_path))
        and args.resume is None
        and os.environ.get("SSCL_ALLOW_EPOCH0_RESTART", "0") != "1"
    )
    if args.distributed:
        flag = torch.tensor(int(experiment_exists), dtype=torch.int32, device=device)
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
        experiment_exists = bool(flag.item())
    if experiment_exists:
        raise FileExistsError(
            f"Experiment directory already exists and is non-empty: {log_base_path}. "
            "Pass a fresh --name or --resume."
        )

    args.log_path = None
    if is_local_writer and logging_enabled:
        os.makedirs(log_base_path, exist_ok=True)
        log_filename = f"out-{args.rank}.log" if args.log_local else "out.log"
        args.log_path = os.path.join(log_base_path, log_filename)

    args.log_level = logging.DEBUG if args.debug else logging.INFO
    setup_logging(args.log_path, args.log_level)
    args.checkpoint_path = os.path.join(log_base_path, "checkpoints") if logging_enabled else None

    if isinstance(args.force_image_size, (tuple, list)) and len(args.force_image_size) == 1:
        args.force_image_size = args.force_image_size[0]

    random_seed(args.seed, 0)
    student_model, preprocess_train, preprocess_val = create_model_and_transforms(
        args.model,
        args.pretrained,
        precision=args.precision,
        device=device,
        jit=args.torchscript,
        force_quick_gelu=args.force_quick_gelu,
        force_custom_text=args.force_custom_text,
        force_patch_dropout=args.force_patch_dropout,
        force_image_size=args.force_image_size,
        pretrained_image=args.pretrained_image,
        image_mean=args.image_mean,
        image_std=args.image_std,
        aug_cfg=args.aug_cfg,
        output_dict=True,
        cache_dir=args.cache_dir if args.cache_dir else None,
        det_image_size=args.det_image_size,
        eval_det_image_size=args.eval_det_image_size,
        dataset_type=args.dataset_type,
        args=args,
    )
    random_seed(args.seed, args.rank)

    teacher_model = create_model(
        args.model,
        args.pretrained,
        device=device,
        precision=args.precision,
        output_dict=True,
        cache_dir=args.cache_dir,
    ).to(args.device)
    for p in teacher_model.parameters():
        p.requires_grad = False
    teacher_model.eval()

    if hasattr(student_model, "visual"):
        args.input_size = student_model.visual.image_size
    elif hasattr(student_model, "vision_model"):
        args.input_size = student_model.vision_model.image_size
    else:
        raise ValueError("student_model must expose 'visual' or 'vision_model'.")

    if args.lock_image:
        student_model.lock_image_tower(
            unlocked_groups=args.lock_image_unlocked_groups,
            freeze_bn_stats=args.lock_image_freeze_bn_stats,
        )
    if args.grad_checkpointing:
        student_model.set_grad_checkpointing()
    student_model = freeze_parameters(student_model, args)

    # Ensure non-visual text parameters are strictly frozen during dense visual adaptation
    for name, param in student_model.named_parameters():
        if param.requires_grad and not (name.startswith("visual.") or name.startswith("vision_model.")):
            param.requires_grad = False

    if args.use_vfm and args.train_data and not args.eval:
        vfm_model = build_vfm(args.use_vfm, args=args).to(args.device)
        vfm_model.eval()
        for p in vfm_model.parameters():
            p.requires_grad = False
    else:
        vfm_model = None

    method = SSCLLoss()
    method.maybe_init_ema(student_model, args)

    args.manual_grad_sync = bool(args.distributed)
    if args.manual_grad_sync:
        _broadcast_manual_model_state(student_model, args)

    trainable_count = sum(p.numel() for p in student_model.parameters() if p.requires_grad)
    if is_master(args):
        logging.info(f"Trainable visual parameters: {trainable_count:,}")
        if logging_enabled:
            with open(os.path.join(log_base_path, "params.txt"), "w", encoding="utf-8") as f:
                for name in sorted(vars(args)):
                    f.write(f"{name}: {getattr(args, name)}\n")

    optimizer = None
    scaler = None
    if args.train_data and not args.eval:
        exclude = lambda n, p: p.ndim < 2 or "bn" in n or "ln" in n or "bias" in n or "logit_scale" in n
        named_parameters = list(student_model.named_parameters())
        gain_or_bias_params = [p for n, p in named_parameters if exclude(n, p) and p.requires_grad]
        rest_params = [p for n, p in named_parameters if (not exclude(n, p)) and p.requires_grad]
        optimizer = optim.AdamW(
            [
                {"params": gain_or_bias_params, "weight_decay": 0.0},
                {"params": rest_params, "weight_decay": args.wd},
            ],
            lr=args.lr,
            betas=(args.beta1, args.beta2),
            eps=args.eps,
        )
        scaler = GradScaler() if args.precision == "amp" else None

    def _load_resume_cleanly() -> int:
        import ctypes
        import gc

        resumed_ep = 0
        total_ranks = int(args.world_size) if args.distributed else 1
        for r in range(total_ranks):
            if int(args.rank) == r:
                ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
                raw_sd = ckpt.get("student_state_dict", ckpt.get("state_dict", ckpt))
                sd = {k: v for k, v in raw_sd.items() if "rope.freqs_" not in k}
                student_model.load_state_dict(sd, strict=False)
                del sd, raw_sd
                if "ema_visual_state_dict" in ckpt and method.ema_visual is not None:
                    ema_sd = {
                        k: v for k, v in ckpt["ema_visual_state_dict"].items() if "rope.freqs_" not in k
                    }
                    method.ema_visual.visual.load_state_dict(ema_sd, strict=False)
                    del ema_sd
                if "epoch" in ckpt and not args.eval:
                    resumed_ep = int(ckpt["epoch"])
                    if method.ema_visual is not None:
                        method.ema_visual.num_updates = max(
                            method.ema_visual.num_updates, resumed_ep * 7000
                        )
                    if optimizer is not None and "optimizer" in ckpt:
                        optimizer.load_state_dict(ckpt["optimizer"])
                    if scaler is not None and "scaler" in ckpt:
                        scaler.load_state_dict(ckpt["scaler"])
                del ckpt
                gc.collect()
                try:
                    ctypes.CDLL("libc.so.6").malloc_trim(0)
                except Exception:
                    pass
            if args.distributed:
                torch.distributed.barrier()
        if is_master(args):
            logging.info(f"Loaded checkpoint '{args.resume}' (start_epoch={resumed_ep})")
        return resumed_ep

    start_epoch = _load_resume_cleanly() if args.resume is not None else 0

    data = get_data(
        args,
        (preprocess_train, preprocess_val),
        epoch=start_epoch,
        tokenizer=get_tokenizer(args.model),
    )
    assert len(data), "At least one train or val dataset must be configured."

    scheduler = None
    if "train" in data and optimizer is not None:
        steps_per_epoch = data["train"].dataloader.num_batches // args.accum_freq
        args.scheduler_steps_per_epoch = int(steps_per_epoch)
        total_steps = steps_per_epoch * args.epochs
        if args.lr_scheduler == "cosine":
            scheduler = cosine_lr(optimizer, args.lr, args.warmup, total_steps)
        elif args.lr_scheduler == "const":
            scheduler = const_lr(optimizer, args.lr, args.warmup, total_steps)
        elif args.lr_scheduler == "const-cooldown":
            cooldown_steps = steps_per_epoch * int(args.epochs_cooldown or 1)
            scheduler = const_lr_cooldown(
                optimizer, args.lr, args.warmup, total_steps,
                cooldown_steps, args.lr_cooldown_power, args.lr_cooldown_end,
            )
        else:
            raise ValueError(f"Unknown lr-scheduler: {args.lr_scheduler}")

    args.save_logs = logging_enabled and is_master(args)
    if args.save_logs:
        os.makedirs(args.checkpoint_path, exist_ok=True)
    if args.distributed:
        torch.distributed.barrier()

    if "train" not in data or args.eval:
        evaluate(student_model, data, start_epoch, args, tag="eval_only", results_filename="results.json")
        return

    if not args.skip_first_eval:
        evaluate(student_model, data, start_epoch, args, tag="init", results_filename="results.json")

    stop_epoch = int(args.stop_after_epoch)
    loop_end_epoch = stop_epoch if stop_epoch > 0 else args.epochs

    for epoch in range(start_epoch, loop_end_epoch):
        if is_master(args):
            logging.info(f"=== Start Epoch {epoch} / {loop_end_epoch} ===")
        train_one_epoch(
            student_model, teacher_model, vfm_model, method,
            data, epoch, optimizer, scaler, scheduler, None, args,
        )
        completed_epoch = epoch + 1

        student_sd = student_model.state_dict()
        if args.alpha < 1.0:
            teacher_sd = teacher_model.state_dict()
            target_sd = student_teacher_ensemble(student_sd, teacher_sd, args.alpha)
        else:
            target_sd = student_sd

        should_stop = stop_epoch > 0 and completed_epoch == stop_epoch
        if args.save_logs:
            ckpt_dict = {
                "epoch": completed_epoch,
                "name": args.name,
                "student_state_dict": student_sd,
                "state_dict": target_sd,
                "optimizer": optimizer.state_dict(),
            }
            if method.ema_visual is not None:
                ckpt_dict["ema_visual_state_dict"] = method.ema_visual.visual.state_dict()
            if scaler is not None:
                ckpt_dict["scaler"] = scaler.state_dict()
            if (
                completed_epoch == args.epochs
                or should_stop
                or (args.save_frequency > 0 and completed_epoch % args.save_frequency == 0)
            ):
                torch.save(ckpt_dict, os.path.join(args.checkpoint_path, f"epoch_{completed_epoch}.pt"))
            if args.delete_previous_checkpoint:
                prev_pt = os.path.join(args.checkpoint_path, f"epoch_{completed_epoch - 1}.pt")
                if os.path.exists(prev_pt):
                    os.remove(prev_pt)

        should_eval = should_stop or (
            args.zeroshot_frequency > 0 and completed_epoch % args.zeroshot_frequency == 0
        )
        if should_eval and "val" in data:
            eval_model = create_model(
                args.model,
                args.pretrained,
                device=device,
                precision=args.precision,
                output_dict=True,
                cache_dir=args.cache_dir,
            ).to(device)
            eval_model.load_state_dict(target_sd)
            evaluate(
                eval_model, data, completed_epoch, args,
                tag=f"ensemble_alpha_{args.alpha}",
                results_filename="results.json",
            )
            if args.eval_raw_student and args.alpha < 1.0:
                eval_model.load_state_dict(student_sd)
                evaluate(
                    eval_model, data, completed_epoch, args,
                    tag="raw_student_alpha_1.0",
                    results_filename="results_raw_student.json",
                )
            extra_alphas_str = str(getattr(args, "eval_extra_alphas", "") or "").strip()
            if extra_alphas_str:
                t_sd_extra = teacher_model.state_dict()
                for tok in extra_alphas_str.split(","):
                    tok = tok.strip()
                    if not tok:
                        continue
                    a_val = float(tok)
                    ens_sd = student_sd if a_val >= 1.0 else student_teacher_ensemble(student_sd, t_sd_extra, a_val)
                    eval_model.load_state_dict(ens_sd)
                    evaluate(
                        eval_model, data, completed_epoch, args,
                        tag=f"ensemble_alpha_{a_val}",
                        results_filename=f"results_alpha_{tok}.json",
                    )
            del eval_model

        if should_stop:
            if args.distributed:
                torch.distributed.barrier()
            if args.save_logs:
                with open(os.path.join(log_base_path, "run_status.json"), "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "status": "complete",
                            "completed_epoch": completed_epoch,
                            "configured_epochs": args.epochs,
                            "completed_at": datetime.now().astimezone().isoformat(),
                        },
                        f,
                        indent=2,
                    )
            break

    if args.save_logs and stop_epoch == 0:
        with open(os.path.join(log_base_path, "run_status.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "status": "complete",
                    "completed_epoch": args.epochs,
                    "configured_epochs": args.epochs,
                    "completed_at": datetime.now().astimezone().isoformat(),
                },
                f,
                indent=2,
            )

    if args.distributed and torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1:])
