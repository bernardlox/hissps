#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-data}"
mkdir -p "${OUT}"
echo "Place the licensed cohorts under ${OUT}:"
echo "  TCIA Osteosarcoma     -> ${OUT}/tcia"
echo "  BTXRD radiographs     -> ${OUT}/btxrd"
echo "  Figshare radiographs  -> ${OUT}/figshare"
echo "Then point a data preset at a manifest with source=manifest manifest_path=<file>."
