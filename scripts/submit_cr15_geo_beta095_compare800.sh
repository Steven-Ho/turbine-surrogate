#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 scripts/submit_cr15_geo_beta095_compare800.py "$@"
