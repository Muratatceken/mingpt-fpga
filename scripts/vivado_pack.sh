#!/usr/bin/env bash
# Package for the Windows Vivado runs (S8: DSP-enabled synthesis at 100 MHz, report_power, xsim): every final
# configuration's sources, engine images, ROM images and expected hashes in one self-contained tree.  The ROM
# images and hashes come from the same reference scripts as the open-source flow (hw_ref.py, cl_ref.py, sc_sim.sh),
# so a green LED16 in Vivado's simulation or on the board means the same bit-exact check as on the Mac.
#   scripts/vivado_pack.sh                 -> build/vivado_pack/ and build/vivado_pack.zip
#   LM=lm_s0 GRU=gru_v2_s0 (default: frozen set of docs/decision/sonuclar/ablation_summary.json)
# Configurations (build/vivado_pack/cfg/<name>/cfg.tcl):
#   open_{lm,gru,rule,fsm}   dec_board_top     24 scenarios x 48 steps (ROM replay)
#   cl_{lm,gru,rule,fsm}     dec_board_cl_top  24 episodes x 80 steps (fixed-point plant in the loop)
#   sc_irq{0,1}              sc_board_top      PicoRV32 + FSM firmware, timer interrupt off / on
# On Windows: see build/vivado_pack/README.txt (vivado_decision.tcl, run_all.bat).
set -euo pipefail
PY="${PYTHON:-$(command -v python3)}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
LM="${LM:-lm_s0}"
GRU="${GRU:-$("$PY" -c "import json; f=json.load(open('docs/decision/sonuclar/ablation_summary.json'))['frozen']; print('gru_s0' if f['gru']=='v1' else 'gru_'+f['gru']+'_s0')")}"
P=build/vivado_pack
rm -rf "$P" build/vivado_pack.zip
mkdir -p "$P/rtl" "$P/mem" "$P/cfg"
cp rtl/decision/dec_pkg.sv rtl/decision/dec_guard.sv rtl/decision/dec_policies.sv rtl/decision/decision_top.sv \
   rtl/decision/dec_board_top.sv rtl/decision/dec_plant_pkg.sv rtl/decision/dec_plant.sv \
   rtl/decision/dec_closed_top.sv rtl/decision/dec_board_cl_top.sv rtl/zoo/zrom.sv rtl/zoo/zdiv.sv rtl/zoo/zoo_core.sv \
   rtl/requant.sv rtl/isqrt_seq.sv rtl/softcore/sc_top.sv rtl/softcore/sc_board_top.sv \
   third_party/picorv32/picorv32.v board/nexys_a7/nexys_a7.xdc tb/tb_dec_board.sv "$P/rtl/"
cp third_party/picorv32/README.md "$P/rtl/picorv32_README.md" 2>/dev/null || true
for m in "$LM" "$GRU"; do
  [ -f "mem/decision/$m/zoo_pkg.sv" ] || { echo "missing mem/decision/$m"; exit 1; }
  mkdir -p "$P/mem/$m"
  cp mem/decision/$m/*.mem mem/decision/$m/zoo_pkg.sv "$P/mem/$m/"
done
SRC_OPEN='rtl/zrom.sv rtl/zdiv.sv rtl/requant.sv rtl/isqrt_seq.sv rtl/zoo_core.sv rtl/dec_pkg.sv rtl/dec_guard.sv rtl/dec_policies.sv rtl/decision_top.sv'
for p in lm gru rule fsm; do
  case "$p" in lm) m=$LM; pid=0; hp=lm ;; gru) m=$GRU; pid=0; hp=lm ;; rule) m=$LM; pid=1; hp=rule ;; fsm) m=$LM; pid=2; hp=fsm ;; esac
  d="$P/cfg/open_$p"; mkdir -p "$d"
  ( cd sw/decision && HW_REF_OUT="$ROOT/$d" "$PY" hw_ref.py "$m" "$hp" 24 48 > /dev/null )
  rm -f "$d"/trace_*.txt
  cat > "$d/cfg.tcl" <<EOF
set top dec_board_top
set model $m
set params [list POLICY $pid NSCEN 24 NSTEP 48]
set roms [list OBS_FILE obs.mem HASH_FILE exp_hash.mem]
set srcs [list $SRC_OPEN rtl/dec_board_top.sv]
set tbdef {}
EOF
  d="$P/cfg/cl_$p"; mkdir -p "$d"
  ( cd sw/decision && CL_REF_OUT="$ROOT/$d" "$PY" cl_ref.py "$m" "$hp" 24 80 > /dev/null )
  rm -f "$d"/trace_*.txt
  cat > "$d/cfg.tcl" <<EOF
set top dec_board_cl_top
set model $m
set params [list POLICY $pid NSCEN 24 NSTEP 80]
set roms [list PAR_FILE params.mem NOISE_FILE noise.mem HASH_FILE exp_hash.mem]
set srcs [list $SRC_OPEN rtl/dec_plant_pkg.sv rtl/dec_plant.sv rtl/dec_closed_top.sv rtl/dec_board_cl_top.sv]
set tbdef {CL}
EOF
done
for i in 0 1; do
  s="build/softcore/fsm_irq$i"
  [ -f "$s/fw.hex" ] || PYTHON="$PY" scripts/sc_sim.sh "$LM" fsm 24 "$i" > /dev/null
  d="$P/cfg/sc_irq$i"; mkdir -p "$d"
  cp "$s/fw.hex" "$s/ref/obs.mem" "$s/ref/exp_hash.mem" "$d/"
  cat > "$d/cfg.tcl" <<EOF
set top sc_board_top
set model {}
set params [list IRQ $i NSCEN 24 NSTEP 48]
set roms [list FW fw.hex OBS_FILE obs.mem HASH_FILE exp_hash.mem]
set srcs [list rtl/picorv32.v rtl/sc_top.sv rtl/sc_board_top.sv]
set tbdef {SC}
EOF
done
cp scripts/vivado_decision.tcl scripts/vivado_decision_all.bat "$P/"
# MicroBlaze V baselines (H3 b1/b2): hardware Tcl, JTAG run script, firmware images built here
PYTHON="$PY" scripts/mbv/mbv_build.sh 100 > /dev/null
mkdir -p "$P/mbv"
cp scripts/mbv/vivado_mbv.tcl scripts/mbv/xsdb_mbv_run.tcl "$P/mbv/"
cp rtl/mbv/mbv_top.sv "$P/rtl/"
for d in build/mbv/*_b1 build/mbv/*_b2; do
  n=$(basename "$d"); mkdir -p "$P/mbv/$n"; cp "$d/fw.elf" "$d/syms.tcl" "$P/mbv/$n/"
done
{
  echo "Vivado package of the decision-stack configurations (generated $(date '+%Y-%m-%d %H:%M'), git $(git rev-parse --short HEAD))"
  echo "LM export: $LM   GRU export: $GRU   part: xc7a100tcsg324-1 (Nexys A7-100T)"
  echo
  echo "One configuration (Vivado 2023.2 or later in PATH, from this directory):"
  echo "  vivado -mode batch -nojournal -source vivado_decision.tcl -tclargs <config> [MHz] [rtlsim|netsim]"
  echo "    MHz     100 (V3 target, default); if timing fails the script rebuilds at 50, then 25"
  echo "    rtlsim  xsim of the RTL with the board testbench (fast); netsim  xsim of the post-route funcsim netlist"
  echo "All configurations: vivado_decision_all.bat"
  echo
  echo "Outputs: out/<config>/ result.json (LUT, FF, BRAM, DSP, WNS, Fmax, power), utilization.rpt, timing.rpt,"
  echo "power.rpt, <config>.bit, sim.log.  Copy out/*/result.json and sim.log back to model/decision/vivado/<config>/"
  echo "on the Mac; sw/decision/hw_report.py adds them to D4.7."
  echo
  echo "MicroBlaze V baselines of H3 (Vivado 2024.1+; b1 caches + 1 ms timer interrupt, b2 neither):"
  echo "  vivado -mode batch -nojournal -source mbv/vivado_mbv.tcl -tclargs b1 100     (and b2)"
  echo "  xsdb mbv/xsdb_mbv_run.tcl b1 lm          (board connected; policies rule fsm gru lm; configs b1 b2)"
  echo "  -> out/mbv_<cfg>/<policy>_cycles.txt, <policy>_summary.txt: copy to model/decision/mbv/<cfg>/ on the Mac"
  echo
  echo "Configurations:"; ls "$P/cfg" | sed 's/^/  /'
} > "$P/README.txt"
( cd build && zip -qr vivado_pack.zip vivado_pack )
echo "$P ($(du -sh "$P" | cut -f1)), build/vivado_pack.zip"
