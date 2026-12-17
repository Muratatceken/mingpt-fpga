/*
 * mbv_main.c -- stand-alone decision self-test on MicroBlaze V (H3 baselines b1 and b2).
 * The decision code is sw/riscv/fw.c itself (bit-exact with sw/decision/hw_ref.py on PicoRV32); this file adds
 * the MicroBlaze V main(): run MBV_NSCEN scenarios of the linked observation ROM, compare every episode hash with
 * the expected one, show the result on the LEDs (as the RTL board tops: LED[7:0] scenarios run, LED[15:8] matched,
 * LED16 green/red) and keep the per-decision cycles in RAM for xsdb_mbv_run.tcl.
 *   b1 (-DIRQ): AXI Timer 0 raises a 1 ms interrupt (an RTOS-like tick) taken by a machine-mode trap handler;
 *               code and data in an AXI BRAM behind the 8 KB instruction and data caches.
 *   b2:         no interrupt; code and data in the local-memory (LMB) BRAM, no cache.
 * Build: scripts/mbv/mbv_build.sh (riscv64-elf-gcc, rv32im) on the Mac.
 */
#define FW_PLATFORM "mbv_platform.h"
#include "fw.c"

volatile uint32_t mbv_dcyc[MBV_NDEC], mbv_trace[MBV_NDEC], mbv_hash[MBV_NSCEN];
volatile uint32_t mbv_n, mbv_scen, mbv_matched, mbv_done, mbv_magic;

#ifdef MBV_HOST_TEST
#include <stdio.h>
volatile uint32_t mbv_host_gpio[4], mbv_host_timer[8];
#else
void *memcpy(void *d, const void *s, size_t n) {
  uint8_t *a = d; const uint8_t *b = s;
  while (n--) *a++ = *b++;
  return d;
}
void *memset(void *d, int c, size_t n) {
  uint8_t *a = d;
  while (n--) *a++ = (uint8_t)c;
  return d;
}
#endif

#ifdef IRQ
#ifndef TICK_CYCLES
#define TICK_CYCLES 25000                        /* 1 ms at 25 MHz; mbv_build.sh sets it from the clock */
#endif
void __attribute__((interrupt("machine"), aligned(4))) mbv_trap(void) {
  uint32_t cause;
  __asm__ volatile("csrr %0, mcause" : "=r"(cause));
  if (cause & 0x80000000u) {                    /* external interrupt: the AXI Timer */
    MBV_TIMER[0] = MBV_TIMER[0] | (1u << 8);    /* T0INT: write 1 to clear */
    ticks++;
  } else {
    FW_DIE();
  }
}
#endif

static void timers_init(void) {
  MBV_TIMER[5] = 0;                             /* TLR1 = 0 */
  MBV_TIMER[4] = 1u << 5;                       /* LOAD1 */
  MBV_TIMER[4] = (1u << 7) | (1u << 4);         /* ENT1 | ARHT1, up-counter: free-running cycle counter */
#ifdef IRQ
  MBV_TIMER[1] = TICK_CYCLES - 2;               /* TLR0 (down-counter reloads TLR0 + 2 cycles) */
  MBV_TIMER[0] = 1u << 5;                       /* LOAD0 */
  MBV_TIMER[0] = (1u << 7) | (1u << 6) | (1u << 4) | (1u << 1);   /* ENT0 | ENIT0 | ARHT0 | UDT0 (down) */
  __asm__ volatile("csrw mtvec, %0" :: "r"((uint32_t)&mbv_trap));
  __asm__ volatile("csrs mie, %0" :: "r"(1u << 11));               /* MEIE */
  __asm__ volatile("csrs mstatus, %0" :: "r"(1u << 3));            /* MIE */
#endif
}

int main(void) {
  MBV_GPIO[1] = 0; MBV_GPIO[3] = 0;             /* outputs */
  MBV_GPIO[0] = 0; MBV_GPIO[2] = 4u;            /* LED16 blue: running */
  timers_init();
#if POLICY == 0
  engine_init();
#endif
  for (uint32_t s = 0; s < MBV_NSCEN; s++) {
    mbv_scen = s;
    episode(s * MBV_NSTEP, MBV_NSTEP);
    if (mbv_hash[s] == EXP_HASH[s]) mbv_matched++;
    MBV_GPIO[0] = (mbv_matched << 8) | (s + 1);
  }
  MBV_GPIO[2] = mbv_matched == MBV_NSCEN ? 2u : 1u;   /* LED16 green (bit 1) / red (bit 0) */
  mbv_magic = 0x600DF00Du;
  mbv_done = 1;
#ifdef MBV_HOST_TEST
  printf("host check: scenarios %u decisions %u matched %u led16 %u\n", (unsigned)MBV_NSCEN, (unsigned)mbv_n,
         (unsigned)mbv_matched, (unsigned)MBV_GPIO[2]);
  return mbv_matched == MBV_NSCEN && mbv_n == MBV_NDEC ? 0 : 1;
#else
  for (;;) {}
#endif
}
