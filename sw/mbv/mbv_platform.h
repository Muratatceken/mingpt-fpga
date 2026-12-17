/*
 * mbv_platform.h -- MicroBlaze V platform layer of sw/riscv/fw.c (H3 baseline b1/b2, Vivado/Vitis on Windows).
 * Included by fw.c through -DFW_PLATFORM='"mbv_platform.h"'; sw/mbv/mbv_main.c holds main().
 *   observation words  OBS_ROM[] of the generated obs_rom.h (sw/mbv/gen_obs.py), linked into the image
 *   cycles             AXI Timer counter 1, free-running up-counter on the CPU clock (no dependence on the
 *                      optional Zicntr counters of MicroBlaze V); instructions retired are not measured (0)
 *   reporting          per decision: cycles and trace word into RAM arrays read back over JTAG (xsdb_mbv_run.tcl)
 * Fixed addresses (scripts/mbv/vivado_mbv.tcl assigns them): AXI GPIO 0x40000000, AXI Timer 0x41C00000.
 */
#ifndef MBV_PLATFORM_H
#define MBV_PLATFORM_H
#include <stdint.h>
#include <stddef.h>
#include "obs_rom.h"

#ifdef MBV_HOST_TEST                                 /* host check of the main loop (scripts/mbv/mbv_build.sh) */
extern volatile uint32_t mbv_host_gpio[4], mbv_host_timer[8];
#define MBV_GPIO  mbv_host_gpio
#define MBV_TIMER mbv_host_timer
#else
#define MBV_GPIO  ((volatile uint32_t *)0x40000000u)   /* 0 LED[15:0] data, 1 tri, 2 LED16 RGB data, 3 tri */
#define MBV_TIMER ((volatile uint32_t *)0x41C00000u)   /* TCSR0 TLR0 TCR0 - TCSR1 TLR1 TCR1 (word offsets 0-2, 4-6) */
#endif

void *memcpy(void *d, const void *s, size_t n);
void *memset(void *d, int c, size_t n);

static inline uint32_t rdcycle(void) { return MBV_TIMER[6]; }          /* TCR1 */
static inline uint32_t rdinstret(void) { return 0; }

extern volatile uint32_t mbv_dcyc[MBV_NDEC], mbv_trace[MBV_NDEC], mbv_hash[MBV_NSCEN];
extern volatile uint32_t mbv_n;

#define FW_OBS_LO(j) OBS_ROM[2 * (j)]
#define FW_OBS_HI(j) OBS_ROM[2 * (j) + 1]
#define FW_REPORT(dc, di, c0, w) \
  do { (void)(di); if (mbv_n < MBV_NDEC) { mbv_dcyc[mbv_n] = (dc); mbv_trace[mbv_n] = (w); } mbv_n++; } while (0)
#define FW_DONE(h) do { mbv_hash[mbv_scen] = (h); } while (0)
#define FW_DIE() do { MBV_GPIO[2] = 1u; for (;;) {} } while (0)
extern volatile uint32_t mbv_scen;
#endif
