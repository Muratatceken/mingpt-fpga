#!/usr/bin/env bash
# WP2.6 benchmark freeze (M2): regenerate every split from the contract into a temporary tree, compare the content
# checksums with the committed manifests and write sw/decision/manifests/benchmark_v1.json (exit 1 on a mismatch).
# The regenerated data (including the closed test split) is only hashed and is deleted on exit.  ~15-25 min.
set -euo pipefail
PY="${PYTHON:-$(command -v python3)}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/dec_bench.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
export DEC_DATA_DIR="$TMP/data" DEC_MANIFEST_DIR="$TMP/manifests"
cd "$ROOT/sw/decision"
"$PY" dataset.py all
"$PY" dataset.py train_v2
"$PY" benchmark.py "$TMP/manifests"
