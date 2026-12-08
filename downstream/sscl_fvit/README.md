# SSCL-FViT (Open-Vocabulary Object Detection)

Downstream open-vocabulary object detection (`OV-COCO` and `OV-LVIS`) integration based on F-ViT and MMDetection (`v2.28`) with frozen SSCL-adapted `EVA02-CLIP` backbones.

## Environment
Tested with PyTorch + MMDetection (`v2.28`) / MMCV on NVIDIA RTX A6000 GPUs.

## Dataset Preparation

### OV-COCO
Organize COCO 2017 and the standard zero-shot COCO split annotations (48 base / 17 novel categories, following F-ViT / CLIPSelf) under `${DATA_ROOT}`:

```text
${DATA_ROOT}/
├── train2017/
├── val2017/
└── zero-shot/
    ├── instances_train2017_seen_2_65_cat.json
    └── instances_val2017_all_2.json
```

### OV-LVIS
Organize COCO 2017 images and LVIS v1 annotations (866 frequent/common base + 337 rare novel categories) under `${DATA_ROOT}`:

```text
${DATA_ROOT}/
├── train2017/
├── val2017/
└── annotations/
    ├── lvis_v1_train_seen_1203_cat.json
    └── lvis_v1_val.json
```

## Usage
Use the top-level launchers from the repository root with the exported SSCL checkpoint:

```bash
# OV-COCO
DATA_ROOT=/path/to/coco2017 \
CKPT_PATH=./runs/sscl_vitb16/sscl_vitb16.pt \
bash scripts/train_fvit_ovcoco.sh

# OV-LVIS
DATA_ROOT=/path/to/lvis_v1 \
CKPT_PATH=./runs/sscl_vitb16/sscl_vitb16.pt \
bash scripts/train_fvit_ovlvis.sh
```
