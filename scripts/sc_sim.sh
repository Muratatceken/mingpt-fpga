#!/usr/bin/env bash
# Soft-core baseline (WP4.5, H3): build the RV32IM decision firmware and run it on PicoRV32 in Verilator against
# sw/decision/hw_ref.py (trace words + episode hash), recording decision cycles and instructions per step.
#   scripts/sc_sim.sh <model> <lm|gru|rule|fsm> [n_scen] [irq]      irq: 0 (b2 proxy, default) | 1 (b1 proxy)
#   <model>: an export under mem/decision/ (lm/gru run its engine images; rule/fsm ignore it but hw_ref needs it)
# Output: build/softcore/<tag>/{fw.elf,fw.hex,cycles.txt,sim.log}; RESULT line on stdout.
# hw_ref.py writes obs.mem / trace_<pol>.txt into build/softcore/<tag>/ref (HW_REF_OUT), so runs can go in parallel.
set -euo pipefail
PY="${PYTHON:-$(command -v python3)}"
export PATH="/opt/homebrew/bin:/usr/bin:$PATH"
XSDK="$(xcode-select -p 2>/dev/null)/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk"
if [ "$(uname)" = Darwin ] && [ -z "${SDKROOT:-}" ] && [ -d "$XSDK" ] && \
   ! xcrun --show-sdk-path 2>/dev/null | grep -q "^$(xcode-select -p)"; then export SDKROOT="$XSDK"; fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
M="$1"; POL="$2"; NS="${3:-24}"; IRQ="${4:-0}"
case "$POL" in lm|gru) PID=0; HP=lm ;; rule) PID=1; HP=rule ;; fsm) PID=2; HP=fsm ;; *) echo "bad policy"; exit 1 ;; esac
TAG="${POL}_${M}_irq${IRQ}"; [ "$PID" != 0 ] && TAG="${POL}_irq${IRQ}"
OUT="build/softcore/$TAG"; mkdir -p "$OUT/gen"
( cd sw/riscv && "$PY" gen_fw.py "$ROOT/$OUT/gen" "$([ "$PID" = 0 ] && echo "$M" || echo none)" > /dev/null )
DEFS=(-DPOLICY=$PID -DSTACK_TOP=0x40000 -DTICK_CYCLES=25000)
[ "$IRQ" = 1 ] && DEFS+=(-DIRQ)
riscv64-elf-gcc -march=rv32im -mabi=ilp32 -O2 -ffreestanding -nostdlib -nostartfiles -fno-builtin \
  "${DEFS[@]}" -I"$OUT/gen" -Isw/riscv -Ithird_party/picorv32 -T sw/riscv/link.ld \
  sw/riscv/start.S sw/riscv/fw.c -lgcc -o "$OUT/fw.elf"
riscv64-elf-objcopy -O binary "$OUT/fw.elf" "$OUT/fw.bin"
"$PY" - "$OUT/fw.bin" "$OUT/fw.hex" <<'EOF'
import sys
b = open(sys.argv[1], "rb").read()
b += b"\0" * (-len(b) % 4)
assert len(b) <= 256 * 1024, "firmware larger than the 256 KB RAM"
open(sys.argv[2], "w").write("".join(f"{int.from_bytes(b[i:i + 4], 'little'):08x}\n" for i in range(0, len(b), 4)))
print(f"firmware {len(b)} bytes", file=sys.stderr)
EOF
mkdir -p "$OUT/ref"
( cd sw/decision && HW_REF_OUT="$ROOT/$OUT/ref" "$PY" hw_ref.py "$M" "$HP" "$NS" >/dev/null )
OBJ="$OUT/obj"; mkdir -p "$OBJ"
verilator --binary --timing -j "${VJOBS:-0}" -O3 -Wno-fatal -Wno-lint -Wno-style -Wno-MULTIDRIVEN \
  third_party/picorv32/picorv32.v rtl/softcore/sc_top.sv tb/tb_sc.sv --top-module tb_sc \
  -GTRACE="\"$OUT/ref/trace_${HP}.txt\"" -GOBS="\"$OUT/ref/obs.mem\"" -GFW="\"$OUT/fw.hex\"" \
  -GCYCFILE="\"$OUT/cycles.txt\"" -GIRQ=$IRQ \
  -Mdir "$OBJ" -o Vtb > "$OBJ/build.log" 2>&1 || { tail -30 "$OBJ/build.log"; exit 1; }
"$OBJ/Vtb" | tee "$OUT/sim.log" | grep -E "RESULT|PASS|FAIL|MISMATCH|TRAP|rror" | head -12
