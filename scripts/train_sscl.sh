#!/usr/bin/env bash
# SSCL Pretraining Launcher (CISC + SGSR on EVA02-CLIP with frozen DINOv2)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
SCALE="${SCALE:-vitb}"
DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to the COCO 2017 root directory}"
EVA_CLIP_CHECKPOINT="${EVA_CLIP_CHECKPOINT:?Set EVA_CLIP_CHECKPOINT to EVA02-CLIP pretrained weights}"
VFM_DINOV2_CKPT="${VFM_DINOV2_CKPT:?Set VFM_DINOV2_CKPT to DINOv2 pretrained weights}"
VFM_DINOV2_REPO="${VFM_DINOV2_REPO:-${REPO_ROOT}/third_party/dinov2}"

MODE="${MODE:-csa_vfm_distill}"
ANCHOR="${ANCHOR:-tethered_ema}"
METHOD="${METHOD:-sscl}"
SGSR_MODE="${SGSR_MODE:-sp_softmax}"

NPROC="${NPROC:-4}"
WORKERS="${WORKERS:-4}"
EPOCHS="${EPOCHS:-6}"
MASTER_PORT="${MASTER_PORT:-29651}"
SEED="${SEED:-0}"

if [[ "${SCALE}" == "vitb" ]]; then
  MODEL_NAME="EVA02-CLIP-B-16"
  MODEL_TAG="vitb16"
  VFM_NAME="dinov2-B"
  EMBED_NPY="${EMBED_NPY:-${REPO_ROOT}/metadata/coco_panoptic_clip_hand_craft_EVACLIP_ViTB16.npy}"
  DET_SIZE="${DET_SIZE:-960}"
  DOWNSAMPLE=16
  UNLOCKED_GROUPS=12
  CROP_SIZE="${CROP_SIZE:-240}"
  CTX_SIZE="${CTX_SIZE:-352}"
  BATCH_SIZE="${BATCH_SIZE:-4}"
  LR="${LR:-1e-5}"
  STCISC_CLIP_SIZE="${STCISC_CLIP_SIZE:-560}"
elif [[ "${SCALE}" == "vitl" ]]; then
  MODEL_NAME="EVA02-CLIP-L-14-336"
  MODEL_TAG="vitl14"
  VFM_NAME="dinov2-L"
  EMBED_NPY="${EMBED_NPY:-${REPO_ROOT}/metadata/coco_panoptic_clip_hand_craft_EVACLIP_ViTL14x336.npy}"
  DET_SIZE="${DET_SIZE:-840}"
  DOWNSAMPLE=14
  UNLOCKED_GROUPS=24
  CROP_SIZE="${CROP_SIZE:-336}"
  CTX_SIZE="${CTX_SIZE:-336}"
  BATCH_SIZE="${BATCH_SIZE:-2}"
  LR="${LR:-1e-5}"
  STCISC_CLIP_SIZE="${STCISC_CLIP_SIZE:-490}"
else
  echo "Unsupported SCALE=${SCALE} (expected 'vitb' or 'vitl')" >&2
  exit 2
fi

ANNO_ROOT="${ANNO_ROOT:-${DATA_ROOT}/annotations}"
VAL_SEGM_ROOT="${VAL_SEGM_ROOT:-${ANNO_ROOT}/panoptic_val2017}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/runs}"
EXP_NAME="${EXP_NAME:-sscl_${MODEL_TAG}}"
EXPORT_ALPHA="${EXPORT_ALPHA:-0.9}"
EXPORT_PATH="${EXPORT_PATH:-${OUTPUT_ROOT}/${EXP_NAME}/${EXP_NAME}.pt}"

for req_path in \
  "${DATA_ROOT}/train2017" \
  "${DATA_ROOT}/val2017" \
  "${ANNO_ROOT}/instances_train2017.json" \
  "${ANNO_ROOT}/panoptic_val2017.json" \
  "${VAL_SEGM_ROOT}" \
  "${EVA_CLIP_CHECKPOINT}" \
  "${VFM_DINOV2_REPO}" \
  "${VFM_DINOV2_CKPT}" \
  "${EMBED_NPY}"; do
  if [[ ! -e "${req_path}" ]]; then
    echo "ERROR: Required path not found: ${req_path}" >&2
    exit 2
  fi
done

# Optional class-agnostic proposal hybrid anchors (defaults to pure grid if absent)
DEFAULT_PROP="${ANNO_ROOT}/coco_proposals.json"
CTX_PROPOSAL_FILE="${CTX_PROPOSAL_FILE:-}"
if [[ -z "${CORE_SOURCE:-}" ]]; then
  if [[ -n "${CTX_PROPOSAL_FILE}" && -f "${CTX_PROPOSAL_FILE}" ]]; then
    CORE_SOURCE="hybrid"
  elif [[ -f "${DEFAULT_PROP}" ]]; then
    CORE_SOURCE="hybrid"
    CTX_PROPOSAL_FILE="${DEFAULT_PROP}"
  else
    CORE_SOURCE="grid"
  fi
fi

PROP_ARGS=()
if [[ "${CORE_SOURCE}" != "grid" ]]; then
  CTX_PROPOSAL_FILE="${CTX_PROPOSAL_FILE:-${DEFAULT_PROP}}"
  if [[ ! -f "${CTX_PROPOSAL_FILE}" ]]; then
    echo "ERROR: CORE_SOURCE=${CORE_SOURCE} requires CTX_PROPOSAL_FILE=${CTX_PROPOSAL_FILE}" >&2
    exit 2
  fi
  PROP_ARGS=(
    --ctx-proposal-ratio "${CTX_PROPOSAL_RATIO:-0.7}"
    --ctx-proposal-file "${CTX_PROPOSAL_FILE}"
    --ctx-proposal-square-scale "${CTX_PROPOSAL_SQUARE_SCALE:-1.0}"
    --ctx-proposal-min-area-ratio 0.005
    --ctx-proposal-max-area-ratio 0.6
    --ctx-proposal-max-aspect-ratio 5.0
    --ctx-proposal-min-visible-ratio 0.3
    --ctx-proposal-max-zero-pad-ratio 0.35
    --ctx-proposal-resample-tries 4
  )
fi

# Optional unlabeled video spatiotemporal correspondence branch (enabled when STCISC_VIDEO_INDEX is provided)
STCISC_VIDEO_INDEX="${STCISC_VIDEO_INDEX:-}"
STCISC_ARGS=()
if [[ -n "${STCISC_VIDEO_INDEX}" && -f "${STCISC_VIDEO_INDEX}" ]]; then
  STCISC_ARGS=(
    --stcisc-weight "${STCISC_WEIGHT:-0.25}"
    --stcisc-mode "${STCISC_MODE:-sst_corr}"
    --stcisc-video-index "${STCISC_VIDEO_INDEX}"
    --stcisc-every-n-steps "${STCISC_EVERY_N_STEPS:-4}"
    --stcisc-batch-size "${STCISC_BATCH_SIZE:-2}"
    --stcisc-clip-size "${STCISC_CLIP_SIZE}"
    --stcisc-dt-min "${STCISC_DT_MIN:-2}"
    --stcisc-dt-max "${STCISC_DT_MAX:-8}"
    --stcisc-temp "${STCISC_TEMP:-0.25}"
    --stcisc-transport-temp "${STCISC_TRANSPORT_TEMP:-0.07}"
    --stcisc-occ-min-gate "${STCISC_OCC_MIN_GATE:-0.15}"
  )
else
  STCISC_ARGS=(--stcisc-weight 0.0)
fi

RESUME_ARGS=()
if [[ -n "${RESUME:-}" ]]; then
  RESUME_ARGS=(--resume "${RESUME}")
fi

LEX_ARGS=()
if [[ -n "${SGSR_OPEN_LEXICON_PATH:-}" ]]; then
  LEX_ARGS+=(--sgsr-open-lexicon-path "${SGSR_OPEN_LEXICON_PATH}")
fi

mkdir -p "${OUTPUT_ROOT}/${EXP_NAME}"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

echo "[SSCL] Launching training (${MODEL_NAME}, DET=${DET_SIZE}, CORE_SOURCE=${CORE_SOURCE}, GPUs=${NPROC}x${BATCH_SIZE}, EPOCHS=${EPOCHS})"

"${PYTHON_BIN}" -m torch.distributed.run \
  --nproc_per_node "${NPROC}" \
  --master_port "${MASTER_PORT}" \
  -m training.main \
  -- \
  --model "${MODEL_NAME}" \
  --pretrained eva \
  --cache-dir "${EVA_CLIP_CHECKPOINT}" \
  --precision amp \
  --mode "${MODE}" \
  --training-method "${METHOD}" \
  --use_vfm "${VFM_NAME}" \
  --vfm-dinov2-repo "${VFM_DINOV2_REPO}" \
  --vfm-dinov2-ckpt "${VFM_DINOV2_CKPT}" \
  --dataset-type square_grid_ctx_distill \
  --test-type coco_panoptic \
  --train-data "${ANNO_ROOT}/instances_train2017.json" \
  --val-data "${ANNO_ROOT}/panoptic_val2017.json" \
  --train-image-root "${DATA_ROOT}/train2017" \
  --val-image-root "${DATA_ROOT}/val2017" \
  --val-segm-root "${VAL_SEGM_ROOT}" \
  --embed-path "${EMBED_NPY}" \
  --logs "${OUTPUT_ROOT}" \
  --name "${EXP_NAME}" \
  --batch-size "${BATCH_SIZE}" \
  --workers "${WORKERS}" \
  --epochs "${EPOCHS}" \
  --lr "${LR}" \
  --wd 0.1 \
  --warmup 1000 \
  --seed "${SEED}" \
  --lock-image \
  --lock-image-unlocked-groups "${UNLOCKED_GROUPS}" \
  --alpha "${EXPORT_ALPHA}" \
  --skip-first-eval \
  --save-frequency 1 \
  --zeroshot-frequency 1 \
  --downsample-factor "${DOWNSAMPLE}" \
  --det-image-size "${DET_SIZE}" \
  --eval-det-image-size "${DET_SIZE}" \
  --image-crop-size "${CROP_SIZE}" \
  --max-boxes 36 \
  --max-split 6 \
  --square-grid-choices 2 3 4 5 6 \
  --square-grid-geometry square_crop \
  --square-crop-max-offset-ratio 0.4 \
  --square-crop-sigma-ratio 2.0 \
  --ctx-core-source "${CORE_SOURCE}" \
  "${PROP_ARGS[@]}" \
  --ctx-sampling-mode patch_aligned_overlap \
  --ctx-views "${CTX_VIEWS:-6}" \
  --ctx-max-boxes "${CTX_MAX_BOXES:-4}" \
  --ctx-image-size "${CTX_SIZE}" \
  --ctx-canvas-size-choices 336 \
  --ctx-position-choices top_left top_right bottom_left bottom_right center \
  --ctx-overlap-min-distance-patches 2 \
  --ctx-overlap-topk 8 \
  --ctx-overlap-edge-bias 0.35 \
  --loss_content_weight 1.0 \
  --loss_resolution_weight "${RES_WEIGHT:-0.5}" \
  --loss_context_paste_weight "${CISC_WEIGHT:-0.5}" \
  --dense-align-loss nce \
  --dense-nce-temperature "${CISC_TEMP:-0.5}" \
  --dense-align-hybrid-alpha "${HYBRID_ALPHA:-0.7}" \
  --ctx-dense-align-loss nce \
  --ctx-nce-temperature "${CISC_TEMP:-0.5}" \
  --ctx-scd-weight "${SCD_WEIGHT:-0.1}" \
  --ctx-scd-temperature 0.07 \
  --loss_context_weight "${SGSR_KERNEL_WEIGHT:-0.25}" \
  --sgsr-mode "${SGSR_MODE}" \
  --sgsr-kernel-weight "${SGSR_KERNEL_WEIGHT:-0.25}" \
  --sgsr-action-weight "${SGSR_ACTION_WEIGHT:-0.0}" \
  --sgsr-omni-weight "${SGSR_OMNI_WEIGHT:-0.15}" \
  --sgsr-omni-vfm-tau 0.45 \
  --sgsr-markov-temp 0.1 \
  --sgsr-seed-pos-temp 0.35 \
  --sgsr-seed-neg-temp 0.5 \
  --sgsr-anchor-source "${ANCHOR}" \
  --sgsr-ema-decay 0.998 \
  --sgsr-teacher-tether 0.45 \
  --sgsr-start-epoch 0.5 \
  --sgsr-ramp-epochs 1.0 \
  --sgsr-neg-beta 0.5 \
  --sgsr-spatial-alpha 0.5 \
  --sgsr-dist-temperature 0.08 \
  --sgsr-kl-weight 0.75 \
  --sgsr-zhuber-weight 0.25 \
  --sgsr-omni-cos-mix 0.75 \
  --sgsr-latent-stuff-modes 3 \
  --sgsr-stuff-proto-beta 0.0 \
  --sgsr-stuff-mode-temp 0.15 \
  --sgsr-stuff-min-sep 0.25 \
  --sgsr-vocab-mode open_lexicon \
  --sgsr-os-role-balanced false \
  --sgsr-os-compositional true \
  --sgsr-fix-stuff-role true \
  --sgsr-syn-neg-guard true \
  --sgsr-tea-sem-ref true \
  --sgsr-part-fg-tau 0.65 \
  --sgsr-part-fg-temp 0.3 \
  --sgsr-kernel-gamma 0.5 \
  --sgsr-kernel-boundary-beta 0.25 \
  --sgsr-max-categories 10 \
  --cisc-sgsr-bridge-alpha 0.25 \
  --cisc-sgsr-bg-gated false \
  --cisc-sgsr-freq-preserve true \
  --cisc-pi-guide-mode max_union \
  --cisc-pi-tau 0.8 \
  --cisc-scd-carve-beta 0.0 \
  --cisc-rel-preserve-weight 0.1 \
  --sgsr-crop-debias-beta 0.3 \
  --sgsr-vl-weighted-centered true \
  --sgsr-vl-weight "${SGSR_VL_WEIGHT:-0.04}" \
  --sgsr-vl-temp 0.05 \
  --sgsr-vl-neg-concepts 32 \
  --sgsr-vl-syn-tau 0.35 \
  --sgsr-vl-neg-margin-weight 0.5 \
  --sgsr-vl-label-smooth 0.1 \
  --sgsr-vl-conf-tau 0.6 \
  --sgsr-vl-margin-conf-tau 0.7 \
  --sgsr-vl-margin-cap 0.02 \
  --sgsr-vl-semihard-start 8 \
  --cisc-vl-weight "${CISC_VL_WEIGHT:-0.1}" \
  --cisc-vl-temp 0.05 \
  "${STCISC_ARGS[@]}" \
  "${LEX_ARGS[@]}" \
  "${RESUME_ARGS[@]}"

FINAL_CKPT="${OUTPUT_ROOT}/${EXP_NAME}/checkpoints/epoch_${EPOCHS}.pt"
if [[ "${AUTO_EXPORT:-true}" == "true" && -f "${FINAL_CKPT}" ]]; then
  echo "[SSCL] Exporting final checkpoint to ${EXPORT_PATH}"
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/export_checkpoint.py" \
    --ckpt "${FINAL_CKPT}" \
    --base-ckpt "${EVA_CLIP_CHECKPOINT}" \
    --out "${EXPORT_PATH}" \
    --alpha "${EXPORT_ALPHA}"
fi
