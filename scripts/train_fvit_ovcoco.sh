#!/usr/bin/env bash
# Downstream Open-Vocabulary Object Detection: F-ViT on OV-COCO (3 epochs)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
FVIT_DIR="${REPO_ROOT}/downstream/sscl_fvit"
cd "${FVIT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to the COCO root containing train2017/, val2017/, and zero-shot/}"
CKPT_PATH="${CKPT_PATH:?Set CKPT_PATH to the exported SSCL EVA02-CLIP checkpoint (.pt)}"
MODEL_ARCH="${MODEL_ARCH:-EVA02-CLIP-B-16}"

if [[ "${MODEL_ARCH}" == *"L-14"* ]]; then
  BASE_CFG="${BASE_CFG:-${FVIT_DIR}/configs/ov_coco/fvit_vitl14_upsample_fpn_bs64_3e_ovcoco_eva_original.py}"
  VLM_OUT_CH=768
  VLM_STRIDE=14
  DEFAULT_OUT="${REPO_ROOT}/runs/fvit_ovcoco_vitl14"
else
  BASE_CFG="${BASE_CFG:-${FVIT_DIR}/configs/ov_coco/fvit_vitb16_upsample_fpn_bs64_3e_ovcoco_eva_original.py}"
  VLM_OUT_CH=512
  VLM_STRIDE=16
  DEFAULT_OUT="${REPO_ROOT}/runs/fvit_ovcoco_vitb16"
fi
OUTPUT_DIR="${OUTPUT_DIR:-${DEFAULT_OUT}}"

IMG_SIZE="${IMG_SIZE:-896}"
SAMPLES_PER_GPU="${SAMPLES_PER_GPU:-16}"
CUMULATIVE_ITERS="${CUMULATIVE_ITERS:-1}"
WORKERS_PER_GPU="${WORKERS_PER_GPU:-4}"
FPN_LAST_MODE="${FPN_LAST_MODE:-csa}"
VLM_DENSE_MODE="${VLM_DENSE_MODE:-csa}"
VLM_ROI_SIZE="${VLM_ROI_SIZE:-7}"
LR="${LR:-0.0001}"
MAX_EPOCHS="${MAX_EPOCHS:-3}"
LR_STEPS="${LR_STEPS:-[2]}"
ALPHA="${ALPHA:-0.05}"
BETA="${BETA:-0.8}"
VLM_TEMP="${VLM_TEMP:-35.0}"
EVAL_FIXED_TEMP="${EVAL_FIXED_TEMP:-60.0}"
NUM_GPUS="${NUM_GPUS:-4}"
DIST_PORT="${DIST_PORT:-29720}"
WARMUP_ITERS=$(( 250 * CUMULATIVE_ITERS ))

mkdir -p "${OUTPUT_DIR}"
export PYTHONPATH="${FVIT_DIR}:${FVIT_DIR}/src:${PYTHONPATH:-}"

if [[ "${CUMULATIVE_ITERS}" -gt 1 ]]; then
  OPTIM_HOOK_BLOCK="auto_scale_lr = dict(enable=False, base_batch_size=64)
fp16 = None
optimizer_config = dict(
    type='GradientCumulativeFp16OptimizerHook',
    cumulative_iters=${CUMULATIVE_ITERS},
    loss_scale=512.0,
    grad_clip=dict(max_norm=1.0, norm_type=2),
    distributed=True,
)"
else
  OPTIM_HOOK_BLOCK="# Default FP16 optimizer hook from base config"
fi

GEN_CFG="${OUTPUT_DIR}/fvit_ovcoco_config.py"
cat <<PYCFG > "${GEN_CFG}"
_base_ = '${BASE_CFG}'
image_size = (${IMG_SIZE}, ${IMG_SIZE})
model = dict(
    backbone=dict(
        model_name='${MODEL_ARCH}',
        pretrained='${CKPT_PATH}',
        fpn_last_mode='${FPN_LAST_MODE}',
        vlm_dense_mode='${VLM_DENSE_MODE}',
        vlm_pre_norm=True,
        bf16_autocast=True,
    ),
    roi_head=dict(
        bbox_head=dict(
            alpha=${ALPHA},
            beta=${BETA},
            vlm_temperature=${VLM_TEMP},
            fixed_temperature=0,
            eval_fixed_temperature=${EVAL_FIXED_TEMP},
        ),
        vlm_roi_extractor=dict(
            type='SingleRoIExtractor',
            roi_layer=dict(
                type='RoIAlign',
                output_size=${VLM_ROI_SIZE},
                sampling_ratio=0,
                use_torchvision=True),
            out_channels=${VLM_OUT_CH},
            featmap_strides=[${VLM_STRIDE}]),
    ),
    test_cfg=dict(
        rcnn=dict(
            score_thr=0.01,
            nms=dict(type='nms', iou_threshold=0.35),
            max_per_img=100,
        ),
    ),
)
img_norm_cfg = dict(
    mean=[122.7709383, 116.7460125, 104.09373615],
    std=[68.5005327, 66.6321579, 70.323163],
    to_rgb=True,
)
train_pipeline = [
    dict(type='LoadImageFromFile', file_client_args=dict(backend='disk')),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=False),
    dict(type='Resize', img_scale=image_size, ratio_range=(0.1, 2.0), multiscale_mode='range', keep_ratio=True),
    dict(type='RandomCrop', crop_type='absolute_range', crop_size=image_size, recompute_bbox=True, allow_negative_crop=True),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(0.01, 0.01)),
    dict(type='RandomFlip', flip_ratio=0.5),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size=image_size),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels']),
]
test_pipeline = [
    dict(type='LoadImageFromFile', file_client_args=dict(backend='disk')),
    dict(
        type='MultiScaleFlipAug',
        img_scale=image_size,
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=True),
            dict(type='RandomFlip'),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='Pad', size=image_size),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img']),
        ],
    ),
]
data = dict(
    samples_per_gpu=${SAMPLES_PER_GPU},
    workers_per_gpu=${WORKERS_PER_GPU},
    train=dict(
        ann_file='${DATA_ROOT}/zero-shot/instances_train2017_seen_2_65_cat.json',
        img_prefix='${DATA_ROOT}/train2017/',
        pipeline=train_pipeline,
    ),
    val=dict(
        ann_file='${DATA_ROOT}/zero-shot/instances_val2017_all_2.json',
        img_prefix='${DATA_ROOT}/val2017/',
        pipeline=test_pipeline,
    ),
    test=dict(
        ann_file='${DATA_ROOT}/zero-shot/instances_val2017_all_2.json',
        img_prefix='${DATA_ROOT}/val2017/',
        pipeline=test_pipeline,
    ),
)
optimizer = dict(type='AdamW', lr=${LR}, betas=(0.9, 0.999), weight_decay=0.1)
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=${WARMUP_ITERS},
    warmup_ratio=0.001,
    step=${LR_STEPS},
)
${OPTIM_HOOK_BLOCK}
runner = dict(type='EpochBasedRunner', max_epochs=${MAX_EPOCHS})
PYCFG

if [[ "${EVAL_ONLY:-false}" != "true" ]]; then
  "${PYTHON_BIN}" -m torch.distributed.run \
    --nproc_per_node="${NUM_GPUS}" \
    --master_port="${DIST_PORT}" \
    train.py "${GEN_CFG}" \
    --work-dir "${OUTPUT_DIR}" \
    --auto-resume \
    --launcher pytorch
fi

EVAL_CKPT="${EVAL_CKPT:-${OUTPUT_DIR}/epoch_${MAX_EPOCHS}.pth}"
if [[ -f "${EVAL_CKPT}" ]]; then
  "${PYTHON_BIN}" -m torch.distributed.run \
    --nproc_per_node="${NUM_GPUS}" \
    --master_port="$(( DIST_PORT + 1 ))" \
    test.py "${GEN_CFG}" "${EVAL_CKPT}" \
    --launcher pytorch \
    --eval bbox
fi
