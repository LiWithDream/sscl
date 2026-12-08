# SSCL: Learning Semantic Consistency for Open-Vocabulary Dense Perception

[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-4b44ce.svg)](https://openreview.net/forum?id=pk1bEKqimS)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

Official implementation of **Learning Semantic Consistency for Open-Vocabulary Dense Perception (SSCL)** (NeurIPS 2026).

**Authors:** Li Ding, Junjie Wang, Jingjun Yang, Jiaze Wang, Libo Qin, Li Jiang, Zhuotao Tian

---

## Overview

Vision-language models such as CLIP exhibit strong image-level alignment, yet adapting them to open-vocabulary dense perception (region classification, object detection, and semantic segmentation) often suffers from context-induced feature drift and noisy spatial-semantic alignment.

**SSCL (Semantic Spatial Consistency Learning)** adapts pretrained CLIP vision encoders via two complementary objectives:

- **Context-Invariant Spatiotemporal Consistency (CISC):** Enforces consistent dense local representations for anchor regions across varying visual contexts, scales, and layouts to mitigate feature drift.
- **Structure-Guided Semantic Refinement (SGSR):** Leverages spatial affinities from a frozen visual foundation model (DINOv2) to refine dense text-patch responses, promoting spatially coherent concept-level alignment without dense mask or box supervision.

---

## Repository Structure

```text
sscl/
├── src/                      # Core SSCL pretraining (CISC + SGSR) & EVA-CLIP/OpenCLIP
├── metadata/                 # Open visual lexicon & COCO-Panoptic text class embeddings
├── scripts/                  # Standalone pretraining, export, eval & downstream scripts
│   ├── train_sscl.sh
│   ├── train_vitb16.sh
│   ├── train_vitl14.sh
│   ├── export_checkpoint.py
│   ├── eval_panoptic.py
│   ├── train_fvit_ovcoco.sh
│   ├── train_fvit_ovlvis.sh
│   └── train_catseg.sh
├── downstream/
│   ├── sscl_fvit/            # Open-vocabulary object detection (F-ViT: OV-COCO / OV-LVIS)
│   └── sscl_catseg/          # Open-vocabulary semantic segmentation (CAT-Seg)
├── third_party/
│   └── dinov2/               # Bundled DINOv2 model utilities (Apache-2.0)
├── LICENSE                   # Apache License 2.0
└── THIRD_PARTY_NOTICES.md    # Upstream attributions and license notices
```

---

## Environment & Setup

Experiments in the paper were conducted on the following hardware:
- **SSCL Pretraining:** 4× NVIDIA RTX PRO 6000 (96 GB) GPUs
- **Downstream Benchmarks (F-ViT & CAT-Seg):** NVIDIA RTX A6000 (48 GB) GPUs

### 1. Core Environment
Python 3.10+ with CUDA-enabled PyTorch:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip install 'git+https://github.com/cocodataset/panopticapi.git'
```

### 2. Downstream Environments
- **Open-Vocabulary Object Detection (`downstream/sscl_fvit/`):** Requires MMDetection (`v2.28`), matching MMCV CUDA build, and `lvis` (`pip install lvis`).
- **Open-Vocabulary Semantic Segmentation (`downstream/sscl_catseg/`):** Requires Detectron2 (`v0.6+`) and standard CAT-Seg dependencies (recommended in a separate environment).

---

## Data & Pretrained Weights Preparation

### 1. Pretrained Foundation Weights
Download the upstream pretrained weights under their respective licenses (not redistributed here):
- **EVA02-CLIP:** `EVA02_CLIP_B_psz16_s8B.pt` (ViT-B/16) and/or `EVA02_CLIP_L_336_psz14_s6B.pt` (ViT-L/14-336) from [EVA-CLIP](https://github.com/baaivision/EVA/tree/master/EVA-CLIP).
- **DINOv2:** `dinov2_vitb14_reg4_pretrain.pth` (ViT-B/14) and/or `dinov2_vitl14_reg4_pretrain.pth` (ViT-L/14) from [DINOv2](https://github.com/facebookresearch/dinov2).

### 2. COCO 2017 (SSCL Pretraining & Open-Vocabulary Region Classification)
Organize COCO 2017 under `${DATA_ROOT}`:

```text
${DATA_ROOT}/
├── train2017/
├── val2017/
└── annotations/
    ├── instances_train2017.json        # Image index for training
    ├── panoptic_val2017.json           # Used only for validation
    ├── panoptic_val2017/               # Used only for validation
    └── coco_proposals.json             # Optional class-agnostic proposals (auto-detected if present)
```

> **Note:** If `coco_proposals.json` is not present (or `CORE_SOURCE=grid` is set), training runs with pure grid anchors. An optional unlabeled video frame index can also be supplied via `STCISC_VIDEO_INDEX` for spatiotemporal consistency (`ST-CISC`, disabled by default).

### 3. Downstream Benchmarks
- **Open-Vocabulary Object Detection (`F-ViT`: OV-COCO & OV-LVIS):** Follow [downstream/sscl_fvit/README.md](downstream/sscl_fvit/README.md) to prepare the zero-shot COCO and LVIS v1 datasets.
- **Open-Vocabulary Semantic Segmentation (`CAT-Seg`):** Follow [downstream/sscl_catseg/datasets/README.md](downstream/sscl_catseg/datasets/README.md) to prepare COCO-Stuff (training) and `ADE20K-150`, `ADE20K-847`, `Pascal Context-59`, `Pascal Context-459`, and `Pascal VOC-20/21` (evaluation) under `${DETECTRON2_DATASETS}`.

---

## Training & Evaluation

### 1. SSCL Pretraining
Pretraining automatically exports the final EVA02-CLIP checkpoint (`./runs/sscl_vitb16/sscl_vitb16.pt` or `./runs/sscl_vitl14/sscl_vitl14.pt`) used across all downstream tasks:

```bash
export DATA_ROOT=/path/to/coco2017
export EVA_CLIP_CHECKPOINT=/path/to/EVA02_CLIP_B_psz16_s8B.pt
export VFM_DINOV2_CKPT=/path/to/dinov2_vitb14_reg4_pretrain.pth
export OUTPUT_ROOT=./runs

# ViT-B/16 @ 960px (4 GPUs, 6 epochs)
bash scripts/train_vitb16.sh

# Pure grid-anchor mode (without external proposals)
CORE_SOURCE=grid bash scripts/train_vitb16.sh

# ViT-L/14-336 @ 840px (4 GPUs, 6 epochs)
EVA_CLIP_CHECKPOINT=/path/to/EVA02_CLIP_L_336_psz14_s6B.pt \
VFM_DINOV2_CKPT=/path/to/dinov2_vitl14_reg4_pretrain.pth \
bash scripts/train_vitl14.sh
```

### 2. Checkpoint Export & Open-Vocabulary Region Classification
```bash
# Optional standalone checkpoint export (already run automatically at the end of pretraining)
python3 scripts/export_checkpoint.py \
  --ckpt ./runs/sscl_vitb16/checkpoints/epoch_6.pt \
  --base-ckpt /path/to/EVA02_CLIP_B_psz16_s8B.pt \
  --out ./runs/sscl_vitb16/sscl_vitb16.pt

# Standalone COCO-Panoptic open-vocabulary region classification evaluation
PYTHONPATH=src torchrun --nproc_per_node=4 scripts/eval_panoptic.py \
  --ckpt ./runs/sscl_vitb16/sscl_vitb16.pt \
  --out-json ./runs/sscl_vitb16/panoptic_eval.json \
  --model EVA02-CLIP-B-16 --pretrained eva \
  --cache-dir /path/to/EVA02_CLIP_B_psz16_s8B.pt \
  --test-type coco_panoptic \
  --val-data /path/to/coco2017/annotations/panoptic_val2017.json \
  --val-image-root /path/to/coco2017/val2017 \
  --val-segm-root /path/to/coco2017/annotations/panoptic_val2017 \
  --embed-path metadata/coco_panoptic_clip_hand_craft_EVACLIP_ViTB16.npy \
  --eval-det-image-size 960 --downsample-factor 16 --mode csa_vfm_distill
```

### 3. Downstream Benchmarks
All downstream benchmarks use the same exported SSCL checkpoint (`./runs/sscl_vitb16/sscl_vitb16.pt`, or `./runs/sscl_vitl14/sscl_vitl14.pt` with `MODEL_ARCH=EVA02-CLIP-L-14-336`):

```bash
# Open-Vocabulary Object Detection (F-ViT OV-COCO)
DATA_ROOT=/path/to/coco2017 \
CKPT_PATH=./runs/sscl_vitb16/sscl_vitb16.pt \
bash scripts/train_fvit_ovcoco.sh

# Open-Vocabulary Object Detection (F-ViT OV-LVIS)
DATA_ROOT=/path/to/lvis_v1 \
CKPT_PATH=./runs/sscl_vitb16/sscl_vitb16.pt \
bash scripts/train_fvit_ovlvis.sh

# Open-Vocabulary Semantic Segmentation (CAT-Seg)
DETECTRON2_DATASETS=/path/to/datasets \
CKPT_PATH=./runs/sscl_vitb16/sscl_vitb16.pt \
bash scripts/train_catseg.sh
```

---

## Citation

If you find this repository helpful for your research, please consider citing our paper:

```bibtex
@inproceedings{ding2026sscl,
  title     = {Learning Semantic Consistency for Open-Vocabulary Dense Perception},
  author    = {Ding, Li and Wang, Junjie and Yang, Jingjun and Wang, Jiaze and Qin, Libo and Jiang, Li and Tian, Zhuotao},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  url       = {https://openreview.net/forum?id=pk1bEKqimS}
}
```

---

## License & Acknowledgements

This repository is released under the [Apache License 2.0](LICENSE). It builds upon [DeCLIP](https://github.com/xiaomoguhz/DeCLIP), [OpenCLIP](https://github.com/mlfoundations/open_clip), [EVA-CLIP](https://github.com/baaivision/EVA), [DINOv2](https://github.com/facebookresearch/dinov2), [Segment Anything](https://github.com/facebookresearch/segment-anything), [F-ViT / CLIPSelf](https://github.com/wusize/CLIPSelf), and [CAT-Seg](https://github.com/cvlab-kaist/CAT-Seg). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream attributions and license notices.
