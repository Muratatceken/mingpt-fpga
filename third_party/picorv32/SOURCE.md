# PicoRV32 (third-party)

- Upstream: https://github.com/YosysHQ/picorv32
- Commit: ef203c2b0a3fb793280f5114941416c425c5b461 (2026-09-07)
- Files: `picorv32.v` (unmodified), `COPYING` (ISC licence)
- Use: the soft-core baseline of H3 (WP4.5) — `rtl/softcore/sc_top.sv` runs the RV32IM decision firmware
  (`sw/riscv/`) in Verilator; open-source proxy for the MicroBlaze V configurations b1/b2 (Windows, Vivado/Vitis).
- `custom_ops.S` (unmodified, from firmware/): PicoRV32 IRQ instruction macros
