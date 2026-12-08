#!/usr/bin/env bash
# Downstream Open-Vocabulary Semantic Segmentation: CAT-Seg on EVA02-CLIP
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SEG_DIR="${REPO_ROOT}/downstream/sscl_catseg"
cd "${SEG_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
export DETECTRON2_DATASETS="${DETECTRON2_DATASETS:?Set DETECTRON2_DATASETS to the Detectron2 datasets root}"
CKPT_PATH="${CKPT_PATH:?Set CKPT_PATH to the exported SSCL EVA02-CLIP checkpoint (.pt)}"
MODEL_ARCH="${MODEL_ARCH:-EVA02-CLIP-B-16}"

if [[ "${MODEL_ARCH}" == *"L-14"* ]]; then
  BASE_CFG="${BASE_CFG:-configs/eva_vitl_336.yaml}"
  CLIP_RES="${CLIP_RES:-336}"
  PATCH_SZ="${PATCH_SZ:-14}"
  SLIDING_OUT_RES="${SLIDING_OUT_RES:-672}"
  DEFAULT_OUT="${REPO_ROOT}/runs/catseg_vitl14"
else
  BASE_CFG="${BASE_CFG:-configs/eva_vitb_448.yaml}"
  CLIP_RES="${CLIP_RES:-448}"
  PATCH_SZ="${PATCH_SZ:-16}"
  SLIDING_OUT_RES="${SLIDING_OUT_RES:-896}"
  DEFAULT_OUT="${REPO_ROOT}/runs/catseg_vitb16"
fi
OUTPUT_DIR="${OUTPUT_DIR:-${DEFAULT_OUT}}"

DENSE_MODE="${DENSE_MODE:-csa}"
CROP_SIZE="${CROP_SIZE:-${CLIP_RES}}"
FEAT_RES=$(( CLIP_RES / PATCH_SZ ))
WIN_SIZE=$(( FEAT_RES / 2 ))
SLIDING_KERNEL="${SLIDING_KERNEL:-${CLIP_RES}}"
SLIDING_OVERLAP="${SLIDING_OVERLAP:-0.5}"
IMS_PER_BATCH="${IMS_PER_BATCH:-4}"
BASE_LR="${BASE_LR:-0.0002}"
CLIP_MULT="${CLIP_MULT:-0.01}"
CLIP_FINETUNE="${CLIP_FINETUNE:-attention}"
MAX_ITER="${MAX_ITER:-80000}"
EVAL_PERIOD="${EVAL_PERIOD:-0}"
CHECKPOINT_PERIOD="${CHECKPOINT_PERIOD:-20000}"
NUM_GPUS="${NUM_GPUS:-4}"
DIST_PORT="${DIST_PORT:-29620}"

mkdir -p "${OUTPUT_DIR}"
export PYTHONPATH="${SEG_DIR}:${SEG_DIR}/cat_seg/src:${PYTHONPATH:-}"

COMMON_OPTS=(
  MODEL.SEM_SEG_HEAD.CLIP_PRETRAINED "${MODEL_ARCH}"
  MODEL.SEM_SEG_HEAD.CACHE_DIR "${CKPT_PATH}"
  MODEL.SEM_SEG_HEAD.DENSE_MODE "${DENSE_MODE}"
  MODEL.SEM_SEG_HEAD.CLIP_RESOLUTION "[${CLIP_RES},${CLIP_RES}]"
  MODEL.SEM_SEG_HEAD.FEATURE_RESOLUTION "[${FEAT_RES},${FEAT_RES}]"
  MODEL.SEM_SEG_HEAD.WINDOW_SIZES "${WIN_SIZE}"
  MODEL.SEM_SEG_HEAD.CLIP_FINETUNE "${CLIP_FINETUNE}"
  INPUT.MIN_SIZE_TRAIN "(${CROP_SIZE},)"
  INPUT.CROP.SIZE "(${CROP_SIZE},${CROP_SIZE})"
  INPUT.SIZE_DIVISIBILITY "${CROP_SIZE}"
  SOLVER.IMS_PER_BATCH "${IMS_PER_BATCH}"
  SOLVER.BASE_LR "${BASE_LR}"
  SOLVER.CLIP_MULTIPLIER "${CLIP_MULT}"
  SOLVER.MAX_ITER "${MAX_ITER}"
  SOLVER.CHECKPOINT_PERIOD "${CHECKPOINT_PERIOD}"
  SOLVER.BF16_AUTOCAST True
  TEST.EVAL_PERIOD "${EVAL_PERIOD}"
  TEST.SLIDING_KERNEL "${SLIDING_KERNEL}"
  TEST.SLIDING_OVERLAP "${SLIDING_OVERLAP}"
  TEST.SLIDING_OUT_RES "[${SLIDING_OUT_RES},${SLIDING_OUT_RES}]"
)

if [[ "${EVAL_ONLY:-false}" != "true" && ! -f "${OUTPUT_DIR}/model_final.pth" ]]; then
  "${PYTHON_BIN}" train_net.py \
    --config-file "${BASE_CFG}" \
    --num-gpus "${NUM_GPUS}" \
    --dist-url "tcp://127.0.0.1:${DIST_PORT}" \
    --resume \
    OUTPUT_DIR "${OUTPUT_DIR}" \
    "${COMMON_OPTS[@]}"
fi

EVAL_WEIGHTS="${EVAL_WEIGHTS:-${OUTPUT_DIR}/model_final.pth}"
if [[ ! -f "${EVAL_WEIGHTS}" ]]; then
  echo "ERROR: Evaluation weights not found: ${EVAL_WEIGHTS}" >&2
  exit 2
fi

BENCHES=(
  "ade150|datasets/ade150.json|ade20k_150_test_sem_seg"
  "pc59|datasets/pc59.json|context_59_test_sem_seg"
  "pc459|datasets/pc459.json|context_459_test_sem_seg"
  "voc20|datasets/voc20.json|voc_2012_test_sem_seg"
  "voc21|datasets/voc20b.json|voc_2012_test_background_sem_seg"
)
if [[ -d "${DETECTRON2_DATASETS}/ADE20K_2021_17_01" ]]; then
  BENCHES+=("ade847|datasets/ade847.json|ade20k_full_sem_seg_freq_val_all")
fi

p_off=1
for item in "${BENCHES[@]}"; do
  IFS="|" read -r b_key b_json b_ds <<< "${item}"
  b_dir="${OUTPUT_DIR}/eval_${b_key}"
  mkdir -p "${b_dir}"
  e_port=$(( DIST_PORT + p_off ))
  p_off=$(( p_off + 1 ))
  "${PYTHON_BIN}" train_net.py \
    --config-file "${BASE_CFG}" \
    --num-gpus "${NUM_GPUS}" \
    --dist-url "tcp://127.0.0.1:${e_port}" \
    --eval-only \
    OUTPUT_DIR "${b_dir}" \
    "${COMMON_OPTS[@]}" \
    MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON "${b_json}" \
    DATASETS.TEST "(\"${b_ds}\",)" \
    TEST.SLIDING_WINDOW True \
    TEST.SLIDING_KERNEL "${SLIDING_KERNEL}" \
    TEST.SLIDING_OVERLAP "${SLIDING_OVERLAP}" \
    TEST.SLIDING_OUT_RES "[${SLIDING_OUT_RES},${SLIDING_OUT_RES}]" \
    MODEL.SEM_SEG_HEAD.POOLING_SIZES "[1,1]" \
    MODEL.WEIGHTS "${EVAL_WEIGHTS}"
done
