# Third-Party Notices

This repository is distributed under the Apache License 2.0 (see [LICENSE](LICENSE)) and incorporates or adapts code from the following open-source projects. All upstream copyright headers and license terms are retained in their respective files.

## Core Vision-Language & Pretraining (`src/`, `third_party/`)
- **DeCLIP** (`https://github.com/xiaomoguhz/DeCLIP`, Apache-2.0): Base dense CLIP pretraining pipeline and training utilities.
- **OpenCLIP** (`https://github.com/mlfoundations/open_clip`, MIT) & **OpenAI CLIP** (MIT): Vision-language model definitions, tokenizers, and BPE vocabulary files under `src/open_clip/`.
- **EVA-CLIP** (`https://github.com/baaivision/EVA`, MIT): EVA02-CLIP ViT architectures, 2D RoPE, and model configuration JSONs under `src/open_clip/eva_clip/`.
- **DINOv2** (`https://github.com/facebookresearch/dinov2`, Apache-2.0): Structural visual foundation model utilities vendored under `third_party/dinov2/` (see `third_party/dinov2/LICENSE`). Pretrained DINOv2 weights are not redistributed and must be obtained directly from upstream under Meta's model license terms.
- **Segment Anything (SAM)** (`https://github.com/facebookresearch/segment-anything`, Apache-2.0): Utilities under `src/segment_anything/`.
- **COCO API / OpenMMLab helpers**: Dataset indexing and evaluation utilities under `src/training/coco_api.py`.

## Downstream Benchmarks (`downstream/`)
- **F-ViT / CLIPSelf & MMDetection** (`downstream/sscl_fvit/`, Apache-2.0): Open-vocabulary object detection architecture, configs, and text embeddings (`datasets/embeddings/*.pt`).
- **CAT-Seg & Detectron2** (`downstream/sscl_catseg/`, Apache-2.0 / MIT): Open-vocabulary semantic segmentation framework and dataset preparation scripts.

## Pretrained Weights & Datasets
Pretrained model checkpoints (`EVA02-CLIP`, `DINOv2`) and benchmark datasets (`COCO`, `LVIS`, `COCO-Stuff`, `ADE20K`, `Pascal Context`, `Pascal VOC`) are **not** redistributed in this repository. Users must download them from their respective official sources and comply with their licenses.
