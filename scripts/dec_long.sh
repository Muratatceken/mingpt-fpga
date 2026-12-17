#!/usr/bin/env bash
# S4 engine checks: token streams past the engine context (ring-buffer KV, pos mod T + wrap) and the 16-bit GRU
# state, bit-exact Python (quant.IntRunner) = C (sw/c/zoo_run.c) = RTL (rtl/zoo/zoo_core.sv, Verilator).
#   scripts/dec_long.sh [model ...]          default: lm_s0 gru_s0_h16 (exports under mem/decision/)
# Per model: 1000-token golden vectors of consecutive validation scenarios (sw/decision/long_tv.py), the C
# simulator and the RTL on all 64 logits of every token. LM models also run decision_top with 8 continuous
# 200-step scenarios (1 001 tokens each) against hw_ref.py (writes build/decision/obs.mem: run alone).
# Summary: docs/decision/sonuclar/long_stream.json
set -euo pipefail
PY="${PYTHON:-$(command -v python3)}"
export PATH="/opt/homebrew/bin:/usr/bin:$PATH"
XSDK="$(xcode-select -p 2>/dev/null)/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk"
if [ "$(uname)" = Darwin ] && [ -z "${SDKROOT:-}" ] && [ -d "$XSDK" ] && \
   ! xcrun --show-sdk-path 2>/dev/null | grep -q "^$(xcode-select -p)"; then export SDKROOT="$XSDK"; fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
MODELS=("$@"); [ ${#MODELS[@]} -eq 0 ] && MODELS=(lm_s0 gru_s0_h16)
OUT=build/decision/long; mkdir -p "$OUT"
cc -O2 -std=c99 -o "$OUT/zoo_run" sw/c/zoo_run.c
LOG="$OUT/dec_long.log"; : > "$LOG"
for m in "${MODELS[@]}"; do
  ( cd sw/decision && "$PY" long_tv.py "$m" --tokens 1000 ) | tee -a "$LOG"
  echo "C $m $("$OUT/zoo_run" "mem/decision/$m" --tv "$OUT/${m}_tv.txt" --reps 1 | grep ^RESULT)" | tee -a "$LOG"
  echo "RTL $m $(TV="$OUT/${m}_tv.txt" scripts/zoo_sim.sh "mem/decision/$m" 1 spec | grep ^RESULT)" | tee -a "$LOG"
  case "$m" in lm*)
    echo "TOP $m $(PYTHON="$PY" scripts/dec_top.sh "$m" lm 8 200 | grep ^RESULT)" | tee -a "$LOG" ;;
  esac
done
"$PY" - "$LOG" <<'EOF'
import json, re, sys
rows = {}
for line in open(sys.argv[1]):
    if line.startswith("{"):
        d = json.loads(line); rows.setdefault(d["name"], {})["tokens"] = d["tokens"]
        continue
    kind, m, rest = line.split(" ", 2)
    kv = dict(re.findall(r"(\w+) (-?\d+)", rest))
    rows.setdefault(m, {})[kind] = {k: int(v) for k, v in kv.items()}
ok = all(r.get(k, {}).get("errors", 0) == 0 for r in rows.values() for k in ("C", "RTL", "TOP"))
json.dump(dict(models=rows, all_bit_exact=ok), open("docs/decision/sonuclar/long_stream.json", "w"), indent=1)
print("long_stream:", "PASS" if ok else "FAIL", json.dumps(rows))
sys.exit(0 if ok else 1)
EOF
