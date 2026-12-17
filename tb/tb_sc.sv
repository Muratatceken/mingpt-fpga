`timescale 1ns/1ps
// Soft-core baseline against sw/decision/hw_ref.py: every trace word and episode hash (as tb_dec_top), plus the
// decision cycles and instructions of every step -> CYCFILE ("scenario step dcyc dinstr stepcyc").
module tb_sc;
  parameter string TRACE   = "build/decision/trace_lm.txt";
  parameter string FW      = "build/softcore/fw.hex";
  parameter string CYCFILE = "build/softcore/cycles.txt";
  parameter string OBS     = "build/decision/obs.mem";
  parameter bit    IRQ     = 1'b0;
  logic clk = 1'b0, rst_n = 1'b0;
  always #5 clk = ~clk;
  logic [31:0] cmd = '0, base = '0, nsteps = '0;
  logic        tr_we, done, exit_v, trap;
  logic [15:0] tr_word;
  logic [31:0] hash, exit_code, dcyc, dinstr, stepcyc;
  sc_top #(.FW(FW), .OBS_FILE(OBS), .IRQ(IRQ)) dut (.*);

  int fd = 0, cf = 0, ns = 0, b = 0, n = 0, err = 0, steps = 0, kk = 0;
  longint h = 0, sum_c = 0, sum_i = 0;
  int exp_w [256];
  int maxc = 0, minc = 0, maxi = 0, mini = 0;
  initial begin
    minc = 1 << 30; mini = 1 << 30;
    repeat (5) @(posedge clk); rst_n = 1'b1;
    fd = $fopen(TRACE, "r");
    cf = $fopen(CYCFILE, "w");
    void'($fscanf(fd, "%d", ns));
    for (int s = 0; s < ns; s++) begin
      void'($fscanf(fd, "%d %d %d", b, n, h));
      for (int k = 0; k < n; k++) void'($fscanf(fd, "%d", exp_w[k]));
      @(negedge clk); base = 32'(b); nsteps = 32'(n); cmd = 32'(s + 1);
      kk = 0;
      do begin                                   // (the previous episode's done pulse may still be high)
        @(posedge clk); #1;
        if (trap) begin $display("TRAP at scenario %0d", s); $finish; end
        if (exit_v) begin $display("FIRMWARE EXIT %h in scenario %0d (0xdead = engine error)", exit_code, s); $finish; end
        if (tr_we) begin
          if (int'(tr_word) != exp_w[kk]) begin
            if (err < 8) $display("TRACE MISMATCH scen %0d step %0d: got %h exp %h", s, kk, tr_word, exp_w[kk]);
            err++;
          end
          $fwrite(cf, "%0d %0d %0d %0d %0d\n", s, kk, dcyc, dinstr, stepcyc);
          $fflush(cf);
          if (tr_word[11]) begin
            sum_c += dcyc; sum_i += dinstr;
            if (int'(dcyc) > maxc) maxc = int'(dcyc);
            if (int'(dcyc) < minc) minc = int'(dcyc);
            if (int'(dinstr) > maxi) maxi = int'(dinstr);
            if (int'(dinstr) < mini) mini = int'(dinstr);
          end
          kk++; steps++;
        end
      end while (!done);
      if (kk != n) begin
        if (err < 8) $display("STEP COUNT scen %0d: %0d trace words, expected %0d", s, kk, n);
        err++;
      end
      if (longint'(hash) != h) begin
        if (err < 8) $display("HASH MISMATCH scen %0d: got %h exp %h", s, hash, h);
        err++;
      end
    end
    @(negedge clk); cmd = 32'hFFFF_FFFF;
    while (!exit_v) @(posedge clk);
    $fclose(cf);
    $display("RESULT softcore irq %0d scenarios %0d steps %0d errors %0d dec_cycles min %0d max %0d mean %0d instr min %0d max %0d mean %0d ticks %0d",
             IRQ, ns, steps, err, minc, maxc, int'(sum_c / steps), mini, maxi, int'(sum_i / steps), exit_code - 1);
    if (err == 0) $display("PASS: soft-core trace and hash identical to hw_ref");
    else $display("FAIL");
    $finish;
  end
endmodule
