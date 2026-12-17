`timescale 1ns/1ps
// Soft-core baseline (WP4.5, H3): PicoRV32 (RV32IM, fast multiplier, divider, barrel shifter, cycle/instret
// counters; optional timer interrupt) with one 256 KB RAM holding the decision firmware (sw/riscv/fw.c) and its
// engine images, the same observation ROM as decision_top, and a small MMIO block.
//   0x0000_0000  RAM (instructions + data), one wait state (ready the cycle after valid)
//   0x1000_0000  MMIO  read: 0 cmd, 1 base, 2 nsteps   write: 4 trace, 5 decision cycles, 6 done (hash), 7 exit,
//                      8 step cycles, 9 decision instructions
//   0x2000_0000  observation ROM, 64-bit words as (low, high) 32-bit halves
module sc_top #(
  parameter string FW       = "build/softcore/fw.hex",
  parameter string OBS_FILE = "build/decision/obs.mem",
  parameter int    NWORDS   = 4096,
  parameter int    MEM_WORDS = 65536,
  parameter bit    IRQ      = 1'b0
) (
  input  logic        clk,
  input  logic        rst_n,
  input  logic [31:0] cmd,
  input  logic [31:0] base,
  input  logic [31:0] nsteps,
  output logic        tr_we,
  output logic [15:0] tr_word,
  output logic        done,
  output logic [31:0] hash,
  output logic        exit_v,
  output logic [31:0] exit_code,
  output logic [31:0] dcyc,
  output logic [31:0] dinstr,
  output logic [31:0] stepcyc,
  output logic        trap
);
  logic        mem_valid, mem_instr, mem_ready;
  logic [31:0] mem_addr, mem_wdata, mem_rdata;
  logic [3:0]  mem_wstrb;

  picorv32 #(
    .ENABLE_COUNTERS(1), .ENABLE_COUNTERS64(0), .ENABLE_REGS_16_31(1), .ENABLE_REGS_DUALPORT(1),
    .BARREL_SHIFTER(1), .COMPRESSED_ISA(0), .ENABLE_MUL(0), .ENABLE_FAST_MUL(1), .ENABLE_DIV(1),
    .ENABLE_IRQ(IRQ), .ENABLE_IRQ_QREGS(IRQ), .ENABLE_IRQ_TIMER(IRQ), .PROGADDR_RESET(32'h0),
    .PROGADDR_IRQ(32'h10), .STACKADDR(32'(MEM_WORDS * 4))
  ) u_cpu (
    .clk(clk), .resetn(rst_n), .trap(trap),
    .mem_valid(mem_valid), .mem_instr(mem_instr), .mem_ready(mem_ready), .mem_addr(mem_addr),
    .mem_wdata(mem_wdata), .mem_wstrb(mem_wstrb), .mem_rdata(mem_rdata),
    .mem_la_read(), .mem_la_write(), .mem_la_addr(), .mem_la_wdata(), .mem_la_wstrb(),
    .pcpi_valid(), .pcpi_insn(), .pcpi_rs1(), .pcpi_rs2(), .pcpi_wr(1'b0), .pcpi_rd(32'd0), .pcpi_wait(1'b0),
    .pcpi_ready(1'b0), .irq(32'd0), .eoi(), .trace_valid(), .trace_data()
  );

  logic [31:0] mem [MEM_WORDS];
  logic [63:0] rom [NWORDS];
  initial begin
    $readmemh(FW, mem);
    $readmemh(OBS_FILE, rom);
  end

  localparam int AW = $clog2(MEM_WORDS);
  localparam int RW = $clog2(NWORDS);
  logic [AW-1:0] wa;
  logic [RW-1:0] ri;
  assign wa = mem_addr[AW+1:2];
  assign ri = mem_addr[RW+2:3];

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      mem_ready <= 1'b0; tr_we <= 1'b0; done <= 1'b0; exit_v <= 1'b0;
      tr_word <= '0; hash <= '0; exit_code <= '0; dcyc <= '0; dinstr <= '0; stepcyc <= '0; mem_rdata <= '0;
    end else begin
      mem_ready <= 1'b0; tr_we <= 1'b0; done <= 1'b0;
      if (mem_valid && !mem_ready) begin
        mem_ready <= 1'b1;
        case (mem_addr[31:28])
          4'h0: begin
            mem_rdata <= mem[wa];
            for (int b = 0; b < 4; b++) if (mem_wstrb[b]) mem[wa][8*b +: 8] <= mem_wdata[8*b +: 8];
          end
          4'h1: begin
            case (mem_addr[7:2])
              6'd0: mem_rdata <= cmd;
              6'd1: mem_rdata <= base;
              6'd2: mem_rdata <= nsteps;
              default: mem_rdata <= '0;
            endcase
            if (|mem_wstrb)
              case (mem_addr[7:2])
                6'd4: begin tr_we <= 1'b1; tr_word <= mem_wdata[15:0]; end
                6'd5: dcyc <= mem_wdata;
                6'd6: begin done <= 1'b1; hash <= mem_wdata; end
                6'd7: begin exit_v <= 1'b1; exit_code <= mem_wdata; end
                6'd8: stepcyc <= mem_wdata;
                6'd9: dinstr <= mem_wdata;
                default: ;
              endcase
          end
          4'h2: mem_rdata <= mem_addr[2] ? rom[ri][63:32] : rom[ri][31:0];
          default: mem_rdata <= '0;
        endcase
      end
    end
  end
endmodule
