#!/usr/bin/env bash
# H3 soft-core baseline, all policies: rule and FSM on the 24 board scenarios, the engine policies (GRU, LM) on
# NS_ENG scenarios (the firmware runs ~10^6-10^7 cycles per decision in Verilator), each without (b2 proxy) and
# with (b1 proxy) a 1 ms timer interrupt; in parallel. Then sw/riscv/sc_report.py -> model/decision/softcore.json,
# docs/decision/sonuclar/softcore.md.
#   scripts/sc_all.sh            (environment: NS_ENG=2, LM=lm_s0, GRU=<frozen GRU s0 export>)
set -euo pipefail
PY="${PYTHON:-$(command -v python3)}"
export PYTHON="$PY"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
NS_ENG="${NS_ENG:-2}"; LM="${LM:-lm_s0}"
GRU="${GRU:-$("$PY" -c "import json; f=json.load(open('docs/decision/sonuclar/ablation_summary.json'))['frozen']; print('gru_s0' if f['gru']=='v1' else 'gru_'+f['gru']+'_s0')")}"
mkdir -p build/softcore
pids=()
for irq in 0 1; do
  VJOBS=2 scripts/sc_sim.sh "$LM" rule 24 $irq > build/softcore/run_rule_$irq.log 2>&1 & pids+=($!)
  VJOBS=2 scripts/sc_sim.sh "$LM" fsm 24 $irq > build/softcore/run_fsm_$irq.log 2>&1 & pids+=($!)
  VJOBS=2 scripts/sc_sim.sh "$GRU" gru "$NS_ENG" $irq > build/softcore/run_gru_$irq.log 2>&1 & pids+=($!)
  VJOBS=2 scripts/sc_sim.sh "$LM" lm "$NS_ENG" $irq > build/softcore/run_lm_$irq.log 2>&1 & pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
grep -h "RESULT\|FAIL" build/softcore/run_*.log || true
( cd sw/riscv && "$PY" sc_report.py --lm "$LM" --gru "$GRU" )
exit $fail
