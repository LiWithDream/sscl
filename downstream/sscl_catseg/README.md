# SSCL-CATSeg (Open-Vocabulary Semantic Segmentation)

Downstream open-vocabulary semantic segmentation integration built on Detectron2 and CAT-Seg with SSCL-adapted `EVA02-CLIP` (`2D RoPE + CSA`) backbones.

## Environment
Tested with PyTorch + Detectron2 (`v0.6+`) on NVIDIA RTX A6000 GPUs.

## Dataset Preparation
Follow [datasets/README.md](datasets/README.md) and run the scripts under `datasets/prepare_*.py` with `DETECTRON2_DATASETS` set to your dataset root.

## Usage
Use the top-level launcher from the repository root with the exported SSCL checkpoint:

```bash
DETECTRON2_DATASETS=/path/to/datasets \
CKPT_PATH=./runs/sscl_vitb16/sscl_vitb16.pt \
bash scripts/train_catseg.sh
```
