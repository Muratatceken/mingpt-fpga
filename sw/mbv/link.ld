/* MicroBlaze V image: one memory (b2: LMB BRAM at 0, b1: cached AXI BRAM at 0x80000000; mbv_build.sh writes
   the origin in place of @ORIGIN@), code, constants, data, bss, 8 KB stack at the top. */
MEMORY { RAM (rwx) : ORIGIN = @ORIGIN@, LENGTH = 128K }
SECTIONS {
  .text : { *(.text.start) *(.text .text.*) } > RAM
  .rodata : { *(.rodata .rodata.* .srodata .srodata.*) } > RAM
  .data : { *(.data .data.* .sdata .sdata.*) } > RAM
  .bss : { . = ALIGN(4); __bss_start = .; *(.bss .bss.* .sbss .sbss.* COMMON) . = ALIGN(4); __bss_end = .; } > RAM
  __stack_top = ORIGIN(RAM) + LENGTH(RAM);
  ASSERT(__bss_end + 8K <= __stack_top, "image + 8 KB stack exceed the 128 KB memory")
  /DISCARD/ : { *(.comment) *(.riscv.attributes) }
}
