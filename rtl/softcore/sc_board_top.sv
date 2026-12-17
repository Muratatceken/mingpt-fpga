`timescale 1ns/1ps
// Nexys A7-100T stand-alone soft-core self-test (H3 baseline; no host, no UART): PicoRV32 runs the decision firmware
// (sw/riscv/fw.c) from BRAM over the same recorded telemetry as dec_board_top.  BTNC runs every scenario and
// compares the firmware's trace hash with the expected hash of sw/decision/hw_ref.py.
//   LED[7:0]  scenarios run      LED[15:8] scenarios whose hash matched
//   LED16_G   all matched (done) LED16_R   at least one mismatch    LED16_B  running
module sc_board_top #(
  parameter int    CLK_MHZ   = 25,
  parameter bit    IRQ       = 1'b0,
  parameter int    NSCEN     = 24,
  parameter int    NSTEP     = 48,
  parameter int    DEB_CYC   = CLK_MHZ * 10_000,          // 10 ms button debounce
  parameter string FW        = "build/softcore/fsm_irq0/fw.hex",
  parameter string OBS_FILE  = "build/softcore/fsm_irq0/ref/obs.mem",
  parameter string HASH_FILE = "build/softcore/fsm_irq0/ref/exp_hash.mem",
  // 128 KB RAM, as in the MicroBlaze V baselines (b1/b2).  The firmware's stack starts at 0x40000 and aliases to the
  // top of this RAM (addresses above the RAM size are ignored).  256 KB (64K words) would map to cascaded RAMB36
  // pairs, which nextpnr-xilinx cannot route and tb/sim_ramb.v does not model.
  parameter int    MEM_WORDS = 32768
) (
  input  logic        CLK100MHZ,
  input  logic        CPU_RESETN,
  input  logic        BTNC,
  output logic [15:0] LED,
  output logic        LED16_R, LED16_G, LED16_B
);
  logic clk, locked;
`ifdef SIM
  assign clk = CLK100MHZ;
  assign locked = 1'b1;
`else
  logic clk_mmcm, clkfb;
  MMCME2_BASE #(.CLKIN1_PERIOD(10.0), .DIVCLK_DIVIDE(1), .CLKFBOUT_MULT_F(10.0),
                .CLKOUT0_DIVIDE_F(1000.0 / CLK_MHZ)) u_mmcm (
    .CLKIN1(CLK100MHZ), .CLKFBIN(clkfb), .CLKFBOUT(clkfb), .CLKOUT0(clk_mmcm), .LOCKED(locked),
    .PWRDWN(1'b0), .RST(1'b0), .CLKFBOUTB(), .CLKOUT0B(), .CLKOUT1(), .CLKOUT1B(), .CLKOUT2(), .CLKOUT2B(),
    .CLKOUT3(), .CLKOUT3B(), .CLKOUT4(), .CLKOUT5(), .CLKOUT6());
  BUFG u_bufg (.I(clk_mmcm), .O(clk));
`endif
  // reset synchroniser
  logic [1:0] rs;
  logic [4:0] rc;
  logic       rst_n;
  always_ff @(posedge clk or negedge locked) begin
    if (!locked) begin rs <= '0; rc <= '0; rst_n <= 1'b0; end
    else begin
      rs <= {rs[0], CPU_RESETN};
      if (!rs[1]) begin rc <= '0; rst_n <= 1'b0; end
      else if (rc != 5'h1F) rc <= rc + 5'd1;
      else rst_n <= 1'b1;
    end
  end
  // BTNC debounce -> one-cycle press
  logic b1, b2, bst, press;
  logic [$clog2(DEB_CYC + 1)-1:0] deb;
  always_ff @(posedge clk) begin
    b1 <= BTNC; b2 <= b1; press <= 1'b0;
    if (!rst_n) begin bst <= 1'b0; deb <= '0; end
    else if (b2 == bst) deb <= '0;
    else if (deb == ($clog2(DEB_CYC + 1))'(DEB_CYC)) begin bst <= b2; deb <= '0; press <= b2; end
    else deb <= deb + 1'b1;
  end
  // expected hashes
  logic [31:0] exp_h [NSCEN];
  initial $readmemh(HASH_FILE, exp_h);
  // soft-core
  logic        d_done, tr_we, exit_v, trap;
  logic [15:0] tr_word;
  logic [31:0] cmd, base, d_hash, exit_code, dcyc, dinstr, stepcyc;
  sc_top #(.FW(FW), .OBS_FILE(OBS_FILE), .NWORDS(NSCEN * NSTEP), .MEM_WORDS(MEM_WORDS), .IRQ(IRQ)) u_sc (
    .clk(clk), .rst_n(rst_n), .cmd(cmd), .base(base), .nsteps(32'(NSTEP)), .tr_we(tr_we), .tr_word(tr_word),
    .done(d_done), .hash(d_hash), .exit_v(exit_v), .exit_code(exit_code), .dcyc(dcyc), .dinstr(dinstr),
    .stepcyc(stepcyc), .trap(trap));
  // scenario sequencer: a new command number starts the next episode (the firmware polls it)
  logic [7:0] s, npass;
  logic       running, fail, allok;
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      s <= '0; npass <= '0; running <= 1'b0; fail <= 1'b0; allok <= 1'b0; cmd <= '0; base <= '0;
    end else begin
      if (trap) fail <= 1'b1;
      if (press && !running) begin
        s <= '0; npass <= '0; fail <= 1'b0; allok <= 1'b0; running <= 1'b1; base <= '0; cmd <= cmd + 32'd1;
      end else if (running && d_done) begin
        if (d_hash == exp_h[s]) npass <= npass + 8'd1; else fail <= 1'b1;
        if (s == 8'(NSCEN - 1)) begin
          running <= 1'b0;
          allok <= (d_hash == exp_h[s]) && !fail;
          s <= s + 8'd1;
        end else begin
          s <= s + 8'd1;
          base <= base + 32'(NSTEP);
          cmd <= cmd + 32'd1;
        end
      end
    end
  end
  assign LED = {npass, s};
  assign LED16_G = allok;
  assign LED16_R = fail;
  assign LED16_B = running;
endmodule
