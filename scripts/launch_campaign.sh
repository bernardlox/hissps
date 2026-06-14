#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT="${1:-configs/experiment/main.yaml}"
python -m hissps.wellsite train --config "${EXPERIMENT}"
