/* start.S -- reset and timer-interrupt entry of the decision firmware (PicoRV32, PROGADDR_IRQ = 0x10).
   IRQ builds (-DIRQ -DTICK_CYCLES=n): a timer interrupt every n cycles increments `ticks` (an RTOS-like tick),
   so the decision latency includes interrupt overhead -- the open-source proxy of MicroBlaze V configuration b1;
   without IRQ: b2.  The handler saves a0/a1 in the PicoRV32 q registers. */
#include "custom_ops.S"
#ifndef TICK_CYCLES
#define TICK_CYCLES 25000
#endif
  .section .text.start
  .global _start
_start:
  j reset
  .balign 16
irq_vec:
#ifdef IRQ
  picorv32_setq_insn(q2, a0)
  picorv32_setq_insn(q3, a1)
  la a0, ticks
  lw a1, 0(a0)
  addi a1, a1, 1
  sw a1, 0(a0)
  li a0, TICK_CYCLES
  picorv32_timer_insn(zero, a0)
  picorv32_getq_insn(a0, q2)
  picorv32_getq_insn(a1, q3)
  picorv32_retirq_insn()
#else
  j irq_vec
#endif
reset:
  li sp, STACK_TOP
  la a0, __bss_start
  la a1, __bss_end
1:
  bgeu a0, a1, 2f
  sw zero, 0(a0)
  addi a0, a0, 4
  j 1b
2:
#ifdef IRQ
  picorv32_maskirq_insn(zero, zero)
  li a0, TICK_CYCLES
  picorv32_timer_insn(zero, a0)
#endif
  call main
3:
  j 3b
