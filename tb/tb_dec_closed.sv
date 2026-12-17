`timescale 1ns/1ps
// dec_closed_top (fixed-point plant + decision path in a loop) against sw/decision/cl_ref.py: every trace word and
// episode hash; also the decision cycles (observation to applied action) and the cycles of a whole loop step.
module tb_dec_closed;
  parameter int    POLICY = 0;
  parameter int    NSCEN  = 24;
  parameter int    NSTEP  = 80;
  parameter string TRACE  = "build/decision/cl/trace_lm.txt";
  logic clk = 1'b0, rst_n = 1'b0;
  always #5 clk = ~clk;
  logic        start = 1'b0, busy, done, tr_we;
  logic [7:0]  scen = '0;
  logic [15:0] tr_word;
  logic [31:0] hash, dec_cycles;
  dec_closed_top #(.POLICY(POLICY), .NSCEN(NSCEN), .NSTEP(NSTEP)) dut (
    .clk(clk), .rst_n(rst_n), .start(start), .scen(scen), .busy(busy), .done(done), .hash(hash), .tr_we(tr_we),
    .tr_word(tr_word), .dec_cycles(dec_cycles));
  int fd = 0, ns = 0, b = 0, n = 0, err = 0, steps = 0, kk = 0;
  longint h = 0, cyc = 0, last = 0, maxstep = 0;
  int exp_w [256];
  int maxcyc = 0, mincyc = 0;
  always @(posedge clk) cyc <= cyc + 1;
  initial begin
    mincyc = 1 << 30;
    repeat (3) @(posedge clk); rst_n = 1'b1;
    fd = $fopen(TRACE, "r");
    void'($fscanf(fd, "%d", ns));
    for (int s = 0; s < ns; s++) begin
      void'($fscanf(fd, "%d %d %d", b, n, h));
      for (int k = 0; k < n; k++) void'($fscanf(fd, "%d", exp_w[k]));
      @(negedge clk); scen = 8'(b); start = 1'b1;
      @(negedge clk); start = 1'b0;
      kk = 0; last = cyc;
      while (!done) begin
        @(posedge clk); #1;
        if (tr_we) begin
          if (int'(tr_word) != exp_w[kk]) begin
            if (err < 8) $display("TRACE MISMATCH scen %0d step %0d: got %h exp %h", s, kk, tr_word, exp_w[kk]);
            err++;
          end
          if (tr_word[11]) begin
            if (int'(dec_cycles) > maxcyc) maxcyc = int'(dec_cycles);
            if (int'(dec_cycles) < mincyc) mincyc = int'(dec_cycles);
          end
          if (cyc - last > maxstep) maxstep = cyc - last;
          last = cyc;
          kk++; steps++;
        end
      end
      if (kk != n) begin
        if (err < 8) $display("STEP COUNT scen %0d: %0d, expected %0d", s, kk, n);
        err++;
      end
      if (longint'(hash) != h) begin
        if (err < 8) $display("HASH MISMATCH scen %0d: got %h exp %h", s, hash, h);
        err++;
      end
    end
    $display("RESULT dec_closed_top policy %0d scenarios %0d steps %0d errors %0d dec_cycles min %0d max %0d loop_step_max %0d",
             POLICY, ns, steps, err, mincyc, maxcyc, maxstep);
    if (err == 0) $display("PASS: closed-loop trace and hash identical to cl_ref");
    else $display("FAIL");
    $finish;
  end
endmodule
