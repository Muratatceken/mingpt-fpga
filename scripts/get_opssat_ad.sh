#!/usr/bin/env bash
# OPSSAT-AD (Ruszczak et al. 2024, CC-BY-4.0, zenodo record 15108715) -> data/opssat_ad/ (not committed).
# Used only by sw/decision/opssat_compare.py (V3 §4.9); sha256 values are checked there.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/opssat_ad
for f in segments.csv dataset.csv LICENSE; do
  [ -s "data/opssat_ad/$f" ] || curl -sSL --fail --max-time 600 -o "data/opssat_ad/$f" \
    "https://zenodo.org/api/records/15108715/files/$f/content"
done
shasum -a 256 data/opssat_ad/segments.csv data/opssat_ad/dataset.csv
