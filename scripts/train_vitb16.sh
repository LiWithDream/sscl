#!/usr/bin/env bash
# SSCL Pretraining (EVA02-CLIP-B/16 @ 960px + frozen DINOv2-B)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCALE="vitb" exec bash "${SCRIPT_DIR}/train_sscl.sh" "$@"
