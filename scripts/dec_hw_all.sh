#!/usr/bin/env bash
# S8 hardware queue (D4.7): every final configuration through the same open-source flow, one job at a time
# (each step writes model/decision/hw.json and the shared build/decision ROM images):
#   open loop     decision_top self-test (dec_board_top): LM, GRU, rule, FSM
#   soft-core     sc_board_top (PicoRV32 + FSM firmware), timer interrupt off / on
#   closed loop   dec_board_cl_top (fixed-point plant + decision path): LM, GRU, rule, FSM
# per configuration: RTL reference check -> Yosys (resources) -> nextpnr 25 MHz (Fmax, utilisation) -> gate-level
# simulation of the synthesised netlist (board self-test green).  Then sw/decision/hw_report.py.
#   scripts/dec_hw_all.sh                 (LM=lm_s0 GRU=<frozen GRU s0 export>; ONLY="open sc cl" to restrict;
#                                          NETLIST_LM=0 skips the ~3 h LM netlist simulations)
# Log: build/decision/hw_all.log
set -uo pipefail
PY="${PYTHON:-$(command -v python3)}"
export PYTHON="$PY"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
LM="${LM:-lm_s0}"
GRU="${GRU:-$("$PY" -c "import json; f=json.load(open('docs/decision/sonuclar/ablation_summary.json'))['frozen']; print('gru_s0' if f['gru']=='v1' else 'gru_'+f['gru']+'_s0')")}"
ONLY="${ONLY:-open sc cl}"
LOG=build/decision/hw_all.log
mkdir -p build/decision
exec > >(tee "$LOG") 2>&1
tag() { sed "s/^/[$1] /"; }
step() { echo "== $(date +%H:%M:%S) $*"; }
model_of() { case "$1" in gru) echo "$GRU" ;; *) echo "$LM" ;; esac; }
netlist_ok() { [ "$1" != lm ] || [ "${NETLIST_LM:-1}" = 1 ]; }

if [[ " $ONLY " == *" open "* ]]; then
  for p in lm gru rule fsm; do
    m="$(model_of $p)"
    step "open loop $p ($m): decision_top vs hw_ref"
    scripts/dec_top.sh "$m" "$p" 24 | tag "$m $p"
    case "$p" in lm|gru) scripts/dec_synth.sh engine "$m" 2>&1 | grep -v "^Warning" | tail -1 ;;
                 *) scripts/dec_synth.sh "$p" "$m" 2>&1 | grep -v "^Warning" | tail -1 ;; esac
    step "open loop $p: place & route 25 MHz"
    scripts/dec_pnr.sh "$m" "$p" 25 2>&1 | grep -E "MHz|SLICE_LUTX|SLICE_FFX|RAMB" | tag "$m $p"
    if netlist_ok "$p"; then
      step "open loop $p: gate-level netlist simulation"
      scripts/dec_netlist_sim.sh "$m" "$p" || echo "[$m $p netlist] FAIL"
    fi
  done
  scripts/dec_synth.sh guard 2>&1 | tail -1
fi

if [[ " $ONLY " == *" sc "* ]]; then
  step "soft-core: Yosys"
  scripts/dec_synth.sh softcore 2>&1 | grep -v "^Warning" | tail -1
  for irq in 0 1; do
    [ -f "build/softcore/fsm_irq$irq/fw.hex" ] || scripts/sc_sim.sh "$LM" fsm 24 "$irq" > /dev/null
    step "soft-core irq $irq: place & route 25 MHz"
    SC=1 IRQ=$irq scripts/dec_pnr.sh "$LM" fsm 25 2>&1 | grep -E "MHz|SLICE_LUTX|SLICE_FFX|RAMB" | tag "softcore irq$irq"
    step "soft-core irq $irq: gate-level netlist simulation"
    SC=1 IRQ=$irq scripts/dec_netlist_sim.sh "$LM" fsm || echo "[softcore irq$irq netlist] FAIL"
  done
fi

if [[ " $ONLY " == *" cl "* ]]; then
  first=1
  for p in fsm rule gru lm; do
    m="$(model_of $p)"
    step "closed loop $p ($m): dec_closed_top vs cl_ref"
    scripts/dec_closed.sh "$m" "$p" 24 | tag "$m $p cl"
    if [ "$first" = 1 ]; then scripts/dec_synth.sh plant 2>&1 | grep -v "^Warning" | tail -1; first=0; fi
    step "closed loop $p: place & route 25 MHz"
    CL=1 scripts/dec_pnr.sh "$m" "$p" 25 2>&1 | grep -E "MHz|SLICE_LUTX|SLICE_FFX|RAMB" | tag "$m $p cl"
    if netlist_ok "$p"; then
      step "closed loop $p: gate-level netlist simulation"
      CL=1 scripts/dec_netlist_sim.sh "$m" "$p" || echo "[$m $p cl netlist] FAIL"
    fi
  done
fi
step "report"
( cd sw/decision && "$PY" hw_report.py --lm "$LM" --gru "$GRU" ) || echo "hw_report FAIL"
step "done"
