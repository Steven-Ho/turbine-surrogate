#!/bin/bash
# Two independent, exclusive 2-node experiments; no Torch import on login node.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 scripts/submit_cr15_geo_lr_next.py "$@"
