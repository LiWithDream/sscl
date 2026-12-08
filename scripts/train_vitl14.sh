#!/usr/bin/env bash
# SSCL Pretraining (EVA02-CLIP-L/14-336 @ 840px + frozen DINOv2-L)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCALE="vitl" exec bash "${SCRIPT_DIR}/train_sscl.sh" "$@"
