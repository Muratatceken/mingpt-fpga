#!/usr/bin/env bash
# Closed loop on the FPGA (WP4.8, S7): dec_closed_top (fixed-point plant + decision path) against
# sw/decision/cl_ref.py (sim_fx.FxPlant + integer policy + guard), Verilator (SIM=icarus: Icarus Verilog via sv2v).
#   scripts/dec_closed.sh <model> [lm|gru|rule|fsm|all] [n_scen] [steps]
# Writes build/decision/cl/ (ROM images, traces, exp_hash.mem): not alongside another dec_closed.sh run.
# Each Verilator RESULT is merged into docs/decision/sonuclar/closed_loop_rtl.json (key <model>_<policy> for the
# engine, else the policy; with the reference's applied-action histogram).
set -euo pipefail
PY="${PYTHON:-$(command -v python3)}"
export PATH="/opt/homebrew/bin:/usr/bin:$PATH"
XSDK="$(xcode-select -p 2>/dev/null)/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk"
if [ "$(uname)" = Darwin ] && [ -z "${SDKROOT:-}" ] && [ -d "$XSDK" ] && \
   ! xcrun --show-sdk-path 2>/dev/null | grep -q "^$(xcode-select -p)"; then export SDKROOT="$XSDK"; fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
M="$1"; WHICH="${2:-all}"; NS="${3:-24}"; STEPS="${4:-80}"
MEM="mem/decision/$M"
[ -f "$MEM/zoo_pkg.sv" ] || { echo "missing $MEM (run export_dec.py first)"; exit 1; }
( cd sw/decision && "$PY" sim_fx.py pkg > /dev/null )
SRC=("$MEM/zoo_pkg.sv" rtl/zoo/zrom.sv rtl/zoo/zdiv.sv rtl/requant.sv rtl/isqrt_seq.sv rtl/zoo/zoo_core.sv
     rtl/decision/dec_pkg.sv rtl/decision/dec_guard.sv rtl/decision/dec_policies.sv rtl/decision/decision_top.sv
     rtl/decision/dec_plant_pkg.sv rtl/decision/dec_plant.sv rtl/decision/dec_closed_top.sv tb/tb_dec_closed.sv)
pols="$WHICH"; [ "$WHICH" = all ] && pols="lm rule fsm"
for p in $pols; do
  case "$p" in lm|gru|engine) PID=0; HP=lm ;; rule) PID=1; HP=rule ;; fsm) PID=2; HP=fsm ;;
    *) echo "bad policy $p"; exit 1 ;; esac
  ( cd sw/decision && "$PY" cl_ref.py "$M" "$HP" "$NS" "$STEPS" )
  OBJ="build/decision/obj_cl_${M}_${p}"
  mkdir -p "$OBJ"
  if [ "${SIM:-verilator}" = icarus ]; then
    sv2v --define=SIM "${SRC[@]}" > "$OBJ/cl.v"
    iverilog -g2012 -o "$OBJ/sim.vvp" -s tb_dec_closed -Ptb_dec_closed.POLICY=$PID -Ptb_dec_closed.NSCEN=$NS \
      -Ptb_dec_closed.NSTEP=$STEPS -Ptb_dec_closed.TRACE="\"build/decision/cl/trace_${HP}.txt\"" "$OBJ/cl.v"
    vvp -n "$OBJ/sim.vvp" | grep -E "RESULT|PASS|FAIL|MISMATCH|rror" | head -12
  else
    verilator --binary --timing --assert -j 0 -Wno-fatal -Wno-lint -Wno-style -Wno-MULTIDRIVEN \
      "${SRC[@]}" --top-module tb_dec_closed -GPOLICY=$PID -GNSCEN=$NS -GNSTEP=$STEPS \
      -GTRACE="\"build/decision/cl/trace_${HP}.txt\"" -Mdir "$OBJ" -o Vtb > "$OBJ/build.log" 2>&1 \
      || { tail -30 "$OBJ/build.log"; exit 1; }
    "$OBJ/Vtb" | grep -E "RESULT|PASS|FAIL|MISMATCH|rror" | head -12 | tee "$OBJ/result.txt"
    "$PY" sw/decision/cl_record.py "$OBJ/result.txt" "$M" "$p"
  fi
done
