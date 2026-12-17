/* decision firmware: one 256 KB RAM at 0 (code, constants, engine images, data, stack at the top) */
MEMORY { RAM (rwx) : ORIGIN = 0x00000000, LENGTH = 256K }
SECTIONS {
  .text : { *(.text.start) *(.text .text.*) } > RAM
  .rodata : { *(.rodata .rodata.* .srodata .srodata.*) } > RAM
  .data : { *(.data .data.* .sdata .sdata.*) } > RAM
  .bss : { . = ALIGN(4); __bss_start = .; *(.bss .bss.* .sbss .sbss.* COMMON) . = ALIGN(4); __bss_end = .; } > RAM
  /DISCARD/ : { *(.comment) *(.riscv.attributes) }
}
