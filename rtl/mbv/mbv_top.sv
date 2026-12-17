`timescale 1ns/1ps
// Nexys A7-100T top of the MicroBlaze V baselines (scripts/mbv/vivado_mbv.tcl): the block design wrapper and the
// board pins.  LED16 RGB as in sw/mbv/mbv_main.c: bit 0 red (a hash mismatched), bit 1 green (all matched),
// bit 2 blue (running).
module mbv_top (
  input  logic        CLK100MHZ,
  input  logic        CPU_RESETN,
  output logic [15:0] LED,
  output logic        LED16_R, LED16_G, LED16_B
);
  logic [2:0] rgb;
  mbv_wrapper u_bd (.CLK100MHZ(CLK100MHZ), .CPU_RESETN(CPU_RESETN), .LED(LED), .LED16(rgb));
  assign {LED16_B, LED16_G, LED16_R} = rgb;
endmodule
