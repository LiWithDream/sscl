"""Clean CLI parameter definitions for SSCL (Base + CISC + Operator-Fused SGSR)."""

import argparse
import ast


def get_default_params(model_name):
    model_name = model_name.lower()
    if "vit" in model_name:
        return {"lr": 5.0e-4, "beta1": 0.9, "beta2": 0.98, "eps": 1.0e-6}
    return {"lr": 5.0e-4, "beta1": 0.9, "beta2": 0.999, "eps": 1.0e-8}


class ParseKwargs(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        kw = {}
        for value in values:
            key, val = value.split("=")
            try:
                kw[key] = ast.literal_eval(val)
            except ValueError:
                kw[key] = str(val)
        setattr(namespace, self.dest, kw)


def parse_args(args):
    parser = argparse.ArgumentParser(description="SSCL Dense CLIP Adaptation")

    # Core model & precision
    parser.add_argument("--model", type=str, default="EVA02-CLIP-B-16")
    parser.add_argument("--pretrained", type=str, default="eva")
    parser.add_argument("--pretrained-image", default=False, action="store_true")
    parser.add_argument("--cache-dir", type=str, default="checkpoints")
    parser.add_argument(
        "--precision",
        choices=["amp", "amp_bf16", "amp_bfloat16", "bf16", "fp16", "fp32"],
        default="amp",
    )
    parser.add_argument(
        "--mode",
        choices=[
            "qq", "kk", "vv", "csa",
            "qq_vfm_distill", "kk_vfm_distill", "vv_vfm_distill",
            "csa_vfm_distill", "all_vfm_distill",
            "maskclip", "vanilla", "sanity_check",
        ],
        default="qq_vfm_distill",
    )
    parser.add_argument(
        "--training-method",
        type=str,
        choices=["sscl", "sgsr_operator", "declip"],
        default="sscl",
    )

    # Freezing & locking
    parser.add_argument("--lock-image", default=False, action="store_true")
    parser.add_argument("--lock-image-unlocked-groups", type=int, default=12)
    parser.add_argument("--lock-image-freeze-bn-stats", default=True, action="store_true")
    parser.add_argument("--grad-checkpointing", default=False, action="store_true")

    # VFM configuration
    parser.add_argument(
        "--use_vfm",
        type=str,
        choices=[
            "", "sam-B", "sam-L", "dinov2-L", "dinov2-B",
            "dinov3-S-16", "dinov3-S+-16", "dinov3-B-16", "dinov3-L-16",
            "dinov3-L+-16", "dinov3-H+-16", "dinov3-7B-16",
            "dino-B-8", "dino-B-16",
        ],
        default="dinov2-B",
    )
    parser.add_argument("--vfm-sam-ckpt", type=str, default="")
    parser.add_argument("--vfm-dinov2-repo", type=str, default="")
    parser.add_argument("--vfm-dinov2-ckpt", type=str, default="")
    parser.add_argument("--vfm-dinov3-hf-dir", type=str, default="")
    parser.add_argument("--vfm-dinov3-repo", type=str, default="")
    parser.add_argument("--vfm-dinov3-ckpt", type=str, default="")
    parser.add_argument("--vfm-dinov3-weights", type=str, default="LVD1689M")
    parser.add_argument("--vfm-dino-repo", type=str, default="")
    parser.add_argument("--vfm-dino-ckpt", type=str, default="")

    # Dataset & resolution
    parser.add_argument(
        "--dataset-type",
        choices=[
            "proposals_distill", "region_clip", "grid_distill",
            "square_grid_ctx_distill", "coco_caption",
        ],
        default="grid_distill",
    )
    parser.add_argument("--test-type", choices=["coco_panoptic"], default="coco_panoptic")
    parser.add_argument("--train-data", type=str, default="")
    parser.add_argument("--val-data", type=str, default="")
    parser.add_argument("--train-image-root", type=str, default="")
    parser.add_argument("--val-image-root", type=str, default="")
    parser.add_argument("--val-segm-root", type=str, default="")
    parser.add_argument("--train-segm-root", type=str, default="")
    parser.add_argument("--train-ceph-root", type=str, default="")
    parser.add_argument("--embed-path", type=str, default="")
    parser.add_argument("--train-embed-path", type=str, default="")
    parser.add_argument("--train-ratio", type=float, default=1.0)
    parser.add_argument("--det-image-size", type=int, default=560)
    parser.add_argument("--eval-det-image-size", type=int, default=-1)
    parser.add_argument("--train-image-size", type=int, default=560)
    parser.add_argument("--downsample-factor", type=int, default=16)
    parser.add_argument("--image-crop-size", type=int, default=-1)
    parser.add_argument("--crop-scale", type=float, default=1.0)
    parser.add_argument("--max-boxes", type=int, default=20)
    parser.add_argument("--max-masks", type=int, default=20)
    parser.add_argument("--max-split", type=int, default=6)
    parser.add_argument("--min-size", type=int, default=8)
    parser.add_argument("--max-size", type=int, default=1024)
    parser.add_argument("--pre-transforms", action="store_true", default=False)
    parser.add_argument("--image-ave-pool", action="store_true", default=False)
    parser.add_argument("--precompute-knn", action="store_true", default=False)

    # Base self-distillation & DeCLIP weights
    parser.add_argument("--loss_content_weight", type=float, default=1.0)
    parser.add_argument(
        "--loss_context_weight",
        "--sgsr-operator-weight",
        dest="loss_context_weight",
        type=float,
        default=0.1,
    )

    # Operator-Fused SGSR parameters
    parser.add_argument(
        "--sgsr-mode",
        choices=["v1_dual", "sp_omni", "sp_softmax"],
        default="v1_dual",
    )
    parser.add_argument("--sgsr-kernel-weight", type=float, default=0.1)
    parser.add_argument("--sgsr-action-weight", type=float, default=0.15)
    parser.add_argument("--sgsr-omni-weight", type=float, default=0.0)
    parser.add_argument(
        "--sgsr-anchor-source",
        choices=["ema", "tethered_ema", "student", "ema_student", "teacher"],
        default="ema",
    )
    parser.add_argument("--sgsr-ema-decay", type=float, default=0.999)
    parser.add_argument("--sgsr-teacher-tether", type=float, default=0.0)
    parser.add_argument("--sgsr-start-epoch", type=float, default=0.25)
    parser.add_argument("--sgsr-ramp-epochs", type=float, default=0.75)
    parser.add_argument("--sgsr-kernel-gamma", type=float, default=0.5)
    parser.add_argument("--sgsr-kernel-boundary-beta", type=float, default=0.25)
    parser.add_argument("--sgsr-part-fg-tau", type=float, default=0.65)
    parser.add_argument("--sgsr-part-fg-temp", type=float, default=0.35)
    parser.add_argument("--sgsr-omni-vfm-tau", type=float, default=0.40)
    parser.add_argument("--sgsr-omni-topk", type=int, default=12)
    parser.add_argument("--sgsr-markov-temp", type=float, default=0.10)
    parser.add_argument("--sgsr-seed-pos-temp", type=float, default=0.35)
    parser.add_argument("--sgsr-seed-neg-temp", type=float, default=0.50)
    parser.add_argument("--sgsr-omni-alpha", type=float, default=0.35)
    parser.add_argument("--sgsr-omni-nce-temp", type=float, default=0.15)
    parser.add_argument("--sgsr-omni-cos-mix", type=float, default=0.5)
    parser.add_argument("--sgsr-latent-stuff-modes", type=int, default=0)
    parser.add_argument("--sgsr-stuff-proto-beta", type=float, default=0.0)
    parser.add_argument("--sgsr-stuff-mode-temp", type=float, default=0.15)
    parser.add_argument("--sgsr-stuff-min-sep", type=float, default=0.25)
    parser.add_argument("--cisc-sgsr-bridge-alpha", type=float, default=0.0)
    parser.add_argument(
        "--cisc-sgsr-bg-gated",
        type=lambda x: str(x).lower() in {"1", "true", "yes"},
        default=False,
    )
    parser.add_argument("--cisc-fn-mask-tau", type=float, default=0.0)
    parser.add_argument(
        "--cisc-pi-guide-mode",
        choices=["none", "pi_only", "soft_hybrid", "max_union"],
        default="none",
    )
    parser.add_argument("--cisc-pi-tau", type=float, default=0.8)
    parser.add_argument("--cisc-boundary-gamma", type=float, default=0.0)
    parser.add_argument("--cisc-scd-carve-beta", type=float, default=0.0)
    parser.add_argument("--cisc-rel-preserve-weight", type=float, default=0.0)
    parser.add_argument("--sgsr-crop-debias-beta", type=float, default=0.0)
    # Open-lexicon dense vision-language alignment & SGSR->CISC semantic bridge
    parser.add_argument("--sgsr-vl-weight", type=float, default=0.0)
    parser.add_argument("--sgsr-vl-temp", type=float, default=0.05)
    parser.add_argument("--sgsr-vl-neg-concepts", type=int, default=32)
    parser.add_argument("--sgsr-vl-syn-tau", type=float, default=0.35)
    parser.add_argument(
        "--cisc-sgsr-freq-preserve",
        type=lambda x: str(x).lower() in {"1", "true", "yes"},
        default=True,
    )
    parser.add_argument("--cisc-vl-weight", type=float, default=0.0)
    parser.add_argument("--cisc-vl-temp", type=float, default=0.05)
    # SGSR concept-role, synonym-guard, and margin alignment options
    parser.add_argument(
        "--sgsr-fix-stuff-role",
        type=lambda x: str(x).lower() in {"1", "true", "yes"},
        default=False,
        help="Pass open-lexicon Stuff/Thing role mask unconditionally when open-lexicon grounding is active.",
    )
    parser.add_argument(
        "--sgsr-ssa-enable",
        type=lambda x: str(x).lower() in {"1", "true", "yes"},
        default=False,
        help="Enable offline synonym/visual-definition bank for teacher-student prompt asymmetry.",
    )
    parser.add_argument("--sgsr-syn-min-cos", type=float, default=0.85)
    parser.add_argument("--sgsr-syn-min-margin", type=float, default=0.05)
    parser.add_argument("--sgsr-syn-max-variants", type=int, default=8)
    parser.add_argument(
        "--sgsr-sar-kappa",
        type=float,
        default=0.0,
        help="Per-query adaptive spatial KL contrast kappa (>0 enables tau_k = sg(std_{r,k}) / kappa; 0 keeps fixed dist_temperature).",
    )
    parser.add_argument(
        "--sgsr-zhuber-fg-balanced",
        type=lambda x: str(x).lower() in {"1", "true", "yes"},
        default=False,
        help="Enable 1:1 foreground/background balanced spatial Huber reduction for small-object gradient parity.",
    )
    parser.add_argument(
        "--sgsr-vl-margin",
        type=lambda x: str(x).lower() in {"1", "true", "yes"},
        default=False,
        help="Enable zero-mean-drift partition positive CE with softplus negative margin alignment.",
    )
    parser.add_argument("--sgsr-vl-neg-margin-weight", type=float, default=0.50)
    parser.add_argument("--sgsr-vl-label-smooth", type=float, default=0.10)
    parser.add_argument(
        "--sgsr-heldout-vocab-path",
        type=str,
        default="",
        help="Path to held-out unseen vocabulary JSON for contrast retention monitoring.",
    )
    parser.add_argument(
        "--sgsr-diag-grad-share",
        type=lambda x: str(x).lower() in {"1", "true", "yes"},
        default=False,
        help="Log dense feature gradient share and unseen contrast ratio on logging steps.",
    )
    # Canonical-anchor synonym guard, bounded-salience action, and confidence-gated weighted-centered VL alignment
    parser.add_argument(
        "--sgsr-syn-neg-guard",
        type=lambda x: str(x).lower() in {"1", "true", "yes"},
        default=False,
        help="Use synonym bank strictly for negative-mining exclusion while preserving canonical text anchors.",
    )
    parser.add_argument(
        "--sgsr-tea-sem-ref",
        type=lambda x: str(x).lower() in {"1", "true", "yes"},
        default=False,
        help="Use crop-debiased frozen teacher dense features as SGSR semantic reference.",
    )
    parser.add_argument(
        "--sgsr-action-bounded",
        type=lambda x: str(x).lower() in {"1", "true", "yes"},
        default=False,
        help="Use std-floored, bounded-salience weighted-centered Huber regression for spatial SGSR action.",
    )
    parser.add_argument("--sgsr-action-fg-boost", type=float, default=3.0)
    parser.add_argument("--sgsr-action-std-floor", type=float, default=0.030)
    parser.add_argument("--sgsr-action-huber-delta", type=float, default=1.0)
    parser.add_argument(
        "--sgsr-vl-weighted-centered",
        type=lambda x: str(x).lower() in {"1", "true", "yes"},
        default=False,
        help="Enable weighted zero-mean-drift centering, confidence/entropy coverage gate, and semi-hard negative mining.",
    )
    parser.add_argument("--sgsr-vl-conf-tau", type=float, default=0.60)
    parser.add_argument("--sgsr-vl-margin-conf-tau", type=float, default=0.70)
    parser.add_argument("--sgsr-vl-margin-cap", type=float, default=0.020)
    parser.add_argument("--sgsr-vl-semihard-start", type=int, default=8)
    # Optional unlabeled video spatiotemporal consistency (ST-CISC) parameters
    parser.add_argument("--stcisc-weight", type=float, default=0.0)
    parser.add_argument(
        "--stcisc-mode",
        choices=["naive_nn", "cycle_soft", "sst_corr"],
        default="sst_corr",
    )
    parser.add_argument("--stcisc-video-index", type=str, default="")
    parser.add_argument("--stcisc-every-n-steps", type=int, default=4)
    parser.add_argument("--stcisc-batch-size", type=int, default=2)
    parser.add_argument("--stcisc-clip-size", type=int, default=560)
    parser.add_argument("--stcisc-dt-min", type=int, default=2)
    parser.add_argument("--stcisc-dt-max", type=int, default=8)
    parser.add_argument("--stcisc-temp", type=float, default=0.25)
    parser.add_argument("--stcisc-transport-temp", type=float, default=0.07)
    parser.add_argument("--stcisc-occ-min-gate", type=float, default=0.15)
    parser.add_argument(
        "--sgsr-mask-kernel-padding",
        type=lambda x: str(x).lower() in {"1", "true", "yes"},
        default=True,
    )
    parser.add_argument("--sgsr-topk-pos", type=int, default=7)
    parser.add_argument("--sgsr-topk-neg", type=int, default=7)
    parser.add_argument("--sgsr-neg-beta", type=float, default=0.5)
    parser.add_argument("--sgsr-spatial-alpha", type=float, default=0.35)
    parser.add_argument("--sgsr-coherence-tau", type=float, default=0.20)
    parser.add_argument("--sgsr-coherence-min-gate", type=float, default=0.05)
    parser.add_argument("--sgsr-dist-temperature", type=float, default=0.04)
    parser.add_argument("--sgsr-kl-weight", type=float, default=1.0)
    parser.add_argument("--sgsr-zhuber-weight", type=float, default=0.5)
    parser.add_argument("--sgsr-zhuber-delta", type=float, default=0.5)
    parser.add_argument(
        "--sgsr-max-categories",
        "--sgsr_max_categories",
        dest="sgsr_max_categories",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--sgsr-prompt-template",
        "--sgsr_prompt_template",
        dest="sgsr_prompt_template",
        type=str,
        default="a photo of {}",
    )
    parser.add_argument(
        "--sgsr-category-json",
        "--sgsr_category_json",
        dest="sgsr_category_json",
        type=str,
        default="",
    )
    parser.add_argument(
        "--sgsr-vocab-mode",
        choices=["gt_coco", "open_lexicon"],
        default="gt_coco",
        help="gt_coco: image-level category tags; open_lexicon: 100% zero-annotation OS-SGSR self-grounding.",
    )
    parser.add_argument(
        "--sgsr-open-lexicon-path",
        type=str,
        default="",
        help="Path to Basic-Level Open Visual Lexicon JSON (defaults to metadata/basic_open_visual_lexicon.json).",
    )
    parser.add_argument("--sgsr-os-min-prob", type=float, default=0.07)
    parser.add_argument("--sgsr-os-min-rayleigh", type=float, default=0.12)
    parser.add_argument("--sgsr-os-hub-beta", type=float, default=0.50)
    parser.add_argument(
        "--sgsr-os-role-balanced",
        type=lambda x: str(x).lower() in {"1", "true", "yes"},
        default=False,
    )
    parser.add_argument(
        "--sgsr-os-compositional",
        type=lambda x: str(x).lower() in {"1", "true", "yes"},
        default=False,
    )
    parser.add_argument("--sgsr-exclude-category-names", type=str, nargs="*", default=[])
    parser.add_argument("--sgsr-exclude-category-ids", type=int, nargs="*", default=[])
    # Compatibility flag read by GridDistillDataset to enable category_fields
    parser.add_argument(
        "--loss-sgsr-weight",
        "--loss_sgsr_weight",
        dest="loss_sgsr_weight",
        type=float,
        default=1.0,
    )
    parser.add_argument("--text-vfm-max-categories", dest="text_vfm_max_categories", type=int, default=0)
    parser.add_argument("--loss-text-vfm-diffusion-weight", dest="loss_text_vfm_diffusion_weight", type=float, default=0.0)

    # CISC (Context-Invariant Spatiotemporal Consistency) parameters
    parser.add_argument("--square-grid-choices", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    parser.add_argument(
        "--square-grid-geometry",
        choices=["square_crop", "aspect_kk_affine", "padded_square_kk", "independent_token_overlap"],
        default="independent_token_overlap",
    )
    parser.add_argument("--square-crop-max-offset-ratio", type=float, default=0.4)
    parser.add_argument("--square-crop-sigma-ratio", type=float, default=0.2)
    parser.add_argument("--ctx-views", type=int, default=6)
    parser.add_argument("--ctx-max-boxes", type=int, default=4)
    parser.add_argument("--ctx-image-size", type=int, default=336)
    parser.add_argument("--ctx-sampling-mode", choices=["paste", "patch_aligned_overlap"], default="patch_aligned_overlap")
    parser.add_argument("--ctx-core-source", choices=["grid", "proposal", "hybrid"], default="grid")
    parser.add_argument("--ctx-proposal-file", type=str, default="")
    parser.add_argument("--ctx-proposal-ratio", type=float, default=0.5)
    parser.add_argument("--ctx-proposal-square-scale", type=float, default=1.0)
    parser.add_argument("--ctx-proposal-min-area-ratio", type=float, default=0.005)
    parser.add_argument("--ctx-proposal-max-area-ratio", type=float, default=0.6)
    parser.add_argument("--ctx-proposal-max-aspect-ratio", type=float, default=5.0)
    parser.add_argument("--ctx-proposal-max-zero-pad-ratio", type=float, default=0.35)
    parser.add_argument("--ctx-proposal-min-visible-ratio", type=float, default=0.3)
    parser.add_argument("--ctx-proposal-resample-tries", type=int, default=4)
    parser.add_argument("--ctx-canvas-ratio-min", type=float, default=2.0)
    parser.add_argument("--ctx-canvas-ratio-max", type=float, default=3.0)
    parser.add_argument("--ctx-blend-px", type=int, default=6)
    parser.add_argument("--ctx-canvas-size-choices", type=int, nargs="+", default=[])
    parser.add_argument("--ctx-position-choices", type=str, nargs="+", default=["center"])
    parser.add_argument("--ctx-overlap-min-distance-patches", type=int, default=2)
    parser.add_argument("--ctx-overlap-topk", type=int, default=8)
    parser.add_argument("--ctx-overlap-edge-bias", type=float, default=0.35)
    parser.add_argument("--ctx-overlap-iou-weight", type=float, default=1.0)
    parser.add_argument("--ctx-overlap-max-iou", type=float, default=1.0)
    parser.add_argument("--ctx-overlap-pad-penalty", type=float, default=0.5)
    parser.add_argument("--ctx-overlap-max-pad-ratio", type=float, default=1.0)
    parser.add_argument("--ctx-overlap-min-view-scale", type=float, default=None)
    parser.add_argument("--ctx-overlap-max-view-scale", type=float, default=None)
    parser.add_argument("--ctx-overlap-scale-sampling", choices=["linspace", "random", "stratified_random"], default="linspace")
    parser.add_argument("--ctx-view-scale-weight-power", type=float, default=0.0)
    parser.add_argument("--ctx-view-agg-alpha", type=float, default=0.0)
    parser.add_argument("--loss_resolution_weight", type=float, default=0.0)
    parser.add_argument("--loss_context_paste_weight", type=float, default=0.0)
    parser.add_argument("--dense-align-loss", choices=["cos", "l1", "hybrid", "nce"], default="nce")
    parser.add_argument("--dense-nce-temperature", type=float, default=0.2)
    parser.add_argument("--dense-align-hybrid-alpha", type=float, default=0.5)
    parser.add_argument("--ctx-dense-align-loss", choices=["", "cos", "l1", "hybrid", "nce"], default="nce")
    parser.add_argument("--ctx-nce-temperature", type=float, default=0.2)
    parser.add_argument("--ctx-scd-weight", type=float, default=0.0)
    parser.add_argument("--ctx-scd-temperature", type=float, default=0.07)

    # Optimization & schedule
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--stop-after-epoch", type=int, default=0)
    parser.add_argument("--max-train-steps-per-epoch", type=int, default=0)
    parser.add_argument("--accum-freq", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--wd", type=float, default=0.1)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--beta1", type=float, default=None)
    parser.add_argument("--beta2", type=float, default=None)
    parser.add_argument("--eps", type=float, default=None)
    parser.add_argument("--grad-clip-norm", type=float, default=None)
    parser.add_argument("--lr-scheduler", type=str, default="cosine")
    parser.add_argument("--skip-scheduler", action="store_true", default=False)
    parser.add_argument("--epochs-cooldown", type=int, default=None)
    parser.add_argument("--lr-cooldown-end", type=float, default=0.0)
    parser.add_argument("--lr-cooldown-power", type=float, default=1.0)

    # Evaluation & checkpointing
    parser.add_argument("--alpha", type=float, default=0.9)
    parser.add_argument("--eval-raw-student", action="store_true", default=True)
    parser.add_argument("--no-eval-raw-student", dest="eval_raw_student", action="store_false")
    parser.add_argument("--eval-extra-alphas", type=str, default="")
    parser.add_argument("--eval", action="store_true", default=False)
    parser.add_argument("--skip-first-eval", action="store_true", default=False)
    parser.add_argument("--zeroshot-frequency", type=int, default=1)
    parser.add_argument("--save-frequency", type=int, default=1)
    parser.add_argument("--save-most-recent", action="store_true", default=False)
    parser.add_argument("--delete-previous-checkpoint", action="store_true", default=False)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--logs", type=str, default="./logs")
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--log-every-n-steps", type=int, default=100)
    parser.add_argument("--log-local", action="store_true", default=False)
    parser.add_argument("--use-tensorboard", action="store_true", default=False)
    parser.add_argument("--debug", action="store_true", default=False)

    # Misc OpenCLIP & DDP flags
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dist-url", type=str, default="env://")
    parser.add_argument("--dist-backend", type=str, default="nccl")
    parser.add_argument("--no-set-device-rank", action="store_true", default=False)
    parser.add_argument("--ddp-static-graph", action="store_true", default=False)
    parser.add_argument("--use-bn-sync", action="store_true", default=False)
    parser.add_argument("--gather-with-grad", action="store_true", default=False)
    parser.add_argument("--force-image-size", type=int, nargs="+", default=None)
    parser.add_argument("--force-quick-gelu", action="store_true", default=False)
    parser.add_argument("--force-patch-dropout", type=float, default=None)
    parser.add_argument("--force-custom-text", action="store_true", default=False)
    parser.add_argument("--torchscript", action="store_true", default=False)
    parser.add_argument("--image-mean", type=float, nargs="+", default=None)
    parser.add_argument("--image-std", type=float, nargs="+", default=None)
    parser.add_argument("--aug-cfg", nargs="*", default={}, action=ParseKwargs)

    parsed = parser.parse_args(args)
    if parsed.eval_det_image_size <= 0:
        parsed.eval_det_image_size = parsed.det_image_size
    if parsed.training_method == "declip":
        parsed.sgsr_max_categories = 0
        parsed.loss_sgsr_weight = 0.0

    default_params = get_default_params(parsed.model)
    for name, val in default_params.items():
        if getattr(parsed, name) is None:
            setattr(parsed, name, val)
    return parsed
