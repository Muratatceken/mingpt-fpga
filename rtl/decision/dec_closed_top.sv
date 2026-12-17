`timescale 1ns/1ps
// Closed loop on the FPGA (WP4.8, S7): the fixed-point plant (dec_plant) and the decision path (decision_top in
// closed-loop mode: tokenizer -> policy -> guard) exchange one observation and one applied action per step.
//   scenario ROM (constants + noise per step) -> plant -> observation -> decision -> action -> plant -> ...
// Trace words and the episode hash as decision_top; the reference is sw/decision/cl_ref.py (sim_fx.FxPlant + the
// integer policy + the guard).
module dec_closed_top #(
  parameter int    POLICY     = 0,
  parameter int    NSCEN      = 24,
  parameter int    NSTEP      = 80,
  parameter string PAR_FILE   = "build/decision/cl/params.mem",
  parameter string NOISE_FILE = "build/decision/cl/noise.mem"
) (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        start,                      // run scenario `scen`
  input  logic [7:0]  scen,
  output logic        busy,
  output logic        done,
  output logic [31:0] hash,
  output logic        tr_we,
  output logic [15:0] tr_word,
  output logic [31:0] dec_cycles
);
  logic        obs_req, obs_valid, act_valid, p_busy;
  logic [63:0] obs_word;
  logic [1:0]  act_applied, act_mode;
  dec_plant #(.NSCEN(NSCEN), .NSTEP(NSTEP), .PAR_FILE(PAR_FILE), .NOISE_FILE(NOISE_FILE)) u_plant (
    .clk(clk), .rst_n(rst_n), .start(start), .scen(scen), .obs_req(obs_req), .obs_valid(obs_valid),
    .obs_word(obs_word), .act_valid(act_valid), .act_applied(act_applied), .act_mode(act_mode), .busy(p_busy));
  decision_top #(.POLICY(POLICY), .CLOSED(1'b1)) u_dec (
    .clk(clk), .rst_n(rst_n), .start(start), .base(16'd0), .nsteps(8'(NSTEP)), .busy(busy), .done(done),
    .hash(hash), .tr_we(tr_we), .tr_word(tr_word), .dec_cycles(dec_cycles),
    .obs_req(obs_req), .obs_valid(obs_valid), .obs_in(obs_word), .act_valid(act_valid), .act_applied(act_applied),
    .act_mode(act_mode));
endmodule
