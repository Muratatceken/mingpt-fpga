`timescale 1ns/1ps
// dec_board_top in simulation (+define+SIM, or the synthesised netlist with -DNETLIST): reset, press BTNC, wait for
// LED16_G (all hashes matched) or LED16_R.  -DCL: the closed-loop board top dec_board_cl_top;
// -DSC: the soft-core self-test sc_board_top.
module tb_dec_board;
  parameter int POLICY = 0;
  parameter bit IRQ = 1'b0;                 // -DSC: timer interrupt of the soft-core firmware
  logic clk = 1'b0, rstn = 1'b0, btn = 1'b0;
  logic [15:0] led;
  logic r, g, b;
  always #5 clk = ~clk;
`ifdef SC
  `define BOARD_TOP sc_board_top
  `define BOARD_PAR #(.DEB_CYC(4), .IRQ(IRQ))
`elsif CL
  `define BOARD_TOP dec_board_cl_top
  `define BOARD_PAR #(.POLICY(POLICY), .DEB_CYC(4))
`else
  `define BOARD_TOP dec_board_top
  `define BOARD_PAR #(.POLICY(POLICY), .DEB_CYC(4))
`endif
`ifdef NETLIST
  // post-synthesis netlist (scripts/dec_netlist_sim.sh): parameters fixed at synthesis (10 ms debounce)
  `BOARD_TOP dut (.CLK100MHZ(clk), .CPU_RESETN(rstn), .BTNC(btn), .LED(led), .LED16_R(r), .LED16_G(g),
                     .LED16_B(b));
`else
  `BOARD_TOP `BOARD_PAR dut (.CLK100MHZ(clk), .CPU_RESETN(rstn), .BTNC(btn), .LED(led),
                                                      .LED16_R(r), .LED16_G(g), .LED16_B(b));
`endif
  longint cyc = 0, hold = 0;
  initial begin
    repeat (5) @(posedge clk); rstn = 1'b1;
    repeat (60) @(posedge clk); btn = 1'b1;
    while (!b && hold < 64'd2_000_000) begin @(posedge clk); hold++; end   // until the debounced press starts a run
    btn = 1'b0;
    while (!g && !r && cyc < 64'd400_000_000) begin @(posedge clk); cyc++; end
    repeat (5) @(posedge clk);
    $display("RESULT board policy %0d: scenarios %0d matched %0d green %0d red %0d cycles %0d", POLICY, led[7:0],
             led[15:8], g, r, cyc);
    if (g && !r) $display("PASS: stand-alone self-test green"); else $display("FAIL");
    $finish;
  end
endmodule
