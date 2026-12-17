`timescale 1ns/1ps
// Fixed-point satellite power plant (WP4.8, S7): sw/decision/sim_fx.py FxPlant, bit for bit, one episode.
// A sequential datapath (one shared 40 x 40 shift-add multiplier, ~42 cycles per product; a step takes a few
// hundred cycles against a 1 s decision period) running the same integer operations:
//   start     load the scenario constants (PAR_FILE, NPAR words per scenario) and reset the state
//   obs_req   actuate (due commands, OC bookkeeping) -> V/I/T codes with the ROM noise -> obs_valid/obs_word
//   act_valid command (applied action, new mode; failed switch from the ROM) -> physics, t -> t+1
// obs_word is the decision_top ROM word: [15:0] v [31:16] i [47:32] t [48] vv [49] iv [50] tv [52:51] gc [53] sup.
// Noise ROM (NOISE_FILE), two words per step: {ni, nv}, {flags, nt}; flags [0] vv [1] iv [2] tv [3] ineff
// [5:4] ground command [6] suppress.  Units, constants and formulas: sim_fx.py; package: dec_plant_pkg.sv.
// An action that arrives while an observation is pending is served first (decision_top sends the step's action
// before it requests the next observation).
module dec_plant
  import dec_plant_pkg::*;
#(
  parameter int    NSCEN      = 24,
  parameter int    NSTEP      = 80,
  parameter string PAR_FILE   = "build/decision/cl/params.mem",
  parameter string NOISE_FILE = "build/decision/cl/noise.mem"
) (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        start,
  input  logic [7:0]  scen,
  input  logic        obs_req,
  output logic        obs_valid,
  output logic [63:0] obs_word,
  input  logic        act_valid,
  input  logic [1:0]  act_applied,
  input  logic [1:0]  act_mode,
  output logic        busy
);
  localparam int F_OC = 1, F_BAT = 2, F_SEN = 3;           // sim.py fault types
  localparam int OC_TRANSIENT = 0, OC_INTERMITTENT = 1;

  // ---------------- ROMs (synchronous)
  localparam int PW = NSCEN * NPAR, NW = NSCEN * NSTEP * 2;
  localparam int PAW = $clog2(PW), NAW = $clog2(NW);
  logic [63:0] prm [PW];
  logic [63:0] nz [NW];
  initial begin
    $readmemh(PAR_FILE, prm);
    $readmemh(NOISE_FILE, nz);
  end
  logic [PAW-1:0] pa;
  logic [NAW-1:0] na;
  logic [63:0]    pd, nd;
  always_ff @(posedge clk) begin
    pd <= prm[pa];
    nd <= nz[na];
  end

  // ---------------- shared multiplier: m_res = (m_a * m_b + 2^(m_s-1)) >>> m_s   (|m_a|, |m_b| < 2^39)
  logic               m_go, m_busy, m_fin, m_done, m_neg;
  logic signed [63:0] m_a, m_b;                      // full width kept for the range check; 40 bits used
  logic [5:0]         m_s, m_cnt;
  logic [79:0]        m_acc, m_mc;
  logic [39:0]        m_mp;
  logic signed [63:0] m_res;
  logic signed [79:0] m_p;
  logic signed [39:0] m_a40, m_b40;
  assign m_a40 = m_a[39:0];
  assign m_b40 = m_b[39:0];
  assign m_p = m_neg ? -$signed(m_acc) : $signed(m_acc);
  always_ff @(posedge clk) begin
    m_done <= 1'b0;
    if (!rst_n) begin
      m_busy <= 1'b0; m_fin <= 1'b0; m_cnt <= '0; m_acc <= '0; m_mc <= '0; m_mp <= '0; m_neg <= 1'b0; m_res <= '0;
    end else if (m_go) begin
      m_busy <= 1'b1; m_fin <= 1'b0; m_cnt <= '0; m_acc <= '0;
      m_neg  <= m_a40[39] ^ m_b40[39];
      m_mc   <= {40'd0, m_a40[39] ? 40'(-m_a40) : 40'(m_a40)};
      m_mp   <= m_b40[39] ? 40'(-m_b40) : 40'(m_b40);
    end else if (m_busy) begin
      if (m_mp[0]) m_acc <= m_acc + m_mc;
      m_mc  <= m_mc << 1;
      m_mp  <= m_mp >> 1;
      m_cnt <= m_cnt + 6'd1;
      if (m_cnt == 6'd39) begin m_busy <= 1'b0; m_fin <= 1'b1; end
    end else if (m_fin) begin
      m_res  <= 64'((m_p + (80'sd1 <<< (m_s - 6'd1))) >>> m_s);
      m_fin  <= 1'b0;
      m_done <= 1'b1;
    end
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk)
    if (rst_n && m_go)
      assert (m_a >= -(64'sd1 <<< 39) && m_a < (64'sd1 <<< 39) && m_b >= -(64'sd1 <<< 39) && m_b < (64'sd1 <<< 39))
        else $error("dec_plant: multiplier operand out of range (%0d, %0d)", m_a, m_b);
`endif

  // ---------------- scenario constants and state
  logic signed [63:0] K [NPAR];
  logic signed [63:0] soc, vp, temp, g, sen_val;
  logic               payload, pend_pl, oc_in, oc_cleared, sen_set;
  logic [1:0]         hk, pend_hk;
  logic signed [16:0] t, pend_t, oc_next;
  logic [7:0]         oc_n;
  // step registers: products are kept as computed (derived values are formed in the operand expressions)
  logic signed [63:0] ibus, ib, r0x, fq, r0d, ocvd, drop, vt, dsoc, va, vb, x, y, heat, cool, gm;
  logic [63:0]        nw0, nw1;
  logic               ineff_r, bat_r;
  logic [1:0]         a_ap, a_md;
  logic               obs_pend, act_pend, mi;
  logic [7:0]         sc_r;
  logic [5:0]         li;

  typedef enum logic [4:0] {S_IDLE, S_LOAD, S_INIT, S_OCU0, S_ACT, S_OCU, S_NZ, S_IB, S_F, S_R0, S_OCV, S_DROP,
                            S_VT, S_OUT, S_CMD, S_SOC, S_SOCU, S_VPA, S_VPB, S_VPU, S_X, S_Y, S_HEAT, S_COOL,
                            S_TU, S_G, S_GU} pst_t;
  pst_t ps;

  // OCV segment of the current SoC (count of breakpoints 1..NOCV-2 at or below it)
  logic [3:0] oj;
  always_comb begin
    oj = '0;
    for (int m = 1; m < NOCV - 1; m++) if (soc >= ocv_s(4'(m))) oj = oj + 4'd1;
  end

  logic signed [16:0] kdelay, konset, kocint;
  assign kdelay = 17'(K[P_DELAY]);
  assign konset = 17'(K[P_ONSET]);
  assign kocint = 17'(K[P_OC_INT]);

  logic               is_oc, is_inter, bat_now, sen_now;
  logic signed [63:0] ihk, r0e, dtu;
  always_comb begin
    is_oc    = K[P_FTYPE] == 64'(F_OC);
    is_inter = is_oc && K[P_OC_KIND] == 64'(OC_INTERMITTENT);
    bat_now  = K[P_FTYPE] == 64'(F_BAT) && t >= konset;
    sen_now  = K[P_FTYPE] == 64'(F_SEN) && t >= konset;
    case (hk)
      2'd0:    ihk = K[P_I_HK0];
      2'd1:    ihk = K[P_I_HK1];
      default: ihk = K[P_I_HK2];
    endcase
    r0e = r0x + r0d;                                   // R0(T) = R0x + mulsh(R0x, f, 30)
    dtu = (T25 - temp > 0) ? T25 - temp : 64'sd0;      // max(0, 25 C - T)
  end

  // one product per state: issue, then take the result into DST_ and go to NXT_
  `define MUL(A_, B_, S_, DST_, NXT_) \
    if (!mi) begin m_go <= 1'b1; m_a <= (A_); m_b <= (B_); m_s <= 6'(S_); mi <= 1'b1; end \
    else if (m_done) begin DST_ <= m_res; mi <= 1'b0; ps <= NXT_; end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      ps <= S_IDLE; busy <= 1'b0; obs_valid <= 1'b0; obs_word <= '0; m_go <= 1'b0; mi <= 1'b0;
      m_a <= '0; m_b <= '0; m_s <= '0;
      obs_pend <= 1'b0; act_pend <= 1'b0; a_ap <= '0; a_md <= '0; pa <= '0; na <= '0; li <= '0; sc_r <= '0;
      for (int i = 0; i < NPAR; i++) K[i] <= '0;
      {soc, vp, temp, g, sen_val} <= '0;
      {payload, pend_pl, oc_in, oc_cleared, sen_set} <= '0;
      {hk, pend_hk} <= '0; t <= '0; pend_t <= '0; oc_next <= '0; oc_n <= '0;
      {ibus, ib, r0x, fq, r0d, ocvd, drop, vt, dsoc, va, vb, x, y, heat, cool, gm} <= '0;
      nw0 <= '0; nw1 <= '0; ineff_r <= 1'b0; bat_r <= 1'b0;
    end else begin
      obs_valid <= 1'b0; m_go <= 1'b0;
      if (obs_req) obs_pend <= 1'b1;
      if (act_valid) begin act_pend <= 1'b1; a_ap <= act_applied; a_md <= act_mode; end
      if (start) begin
        sc_r <= scen; li <= '0; busy <= 1'b1; obs_pend <= 1'b0; act_pend <= 1'b0; mi <= 1'b0;
        ps <= S_LOAD;
      end else case (ps)
        S_IDLE: begin
          busy <= 1'b0;
          if (act_pend) begin act_pend <= 1'b0; busy <= 1'b1; ps <= S_CMD; end
          else if (obs_pend) begin obs_pend <= 1'b0; busy <= 1'b1; ps <= S_ACT; end
        end
        // ---------------- episode start: constants (two-cycle ROM pipeline), initial state (FxPlant.reset)
        S_LOAD: begin
          pa <= PAW'(32'(sc_r) * NPAR + 32'(li));
          if (li >= 6'd2) K[li - 6'd2] <= pd;
          li <= li + 6'd1;
          if (li == 6'(NPAR + 1)) ps <= S_INIT;
        end
        S_INIT: begin
          t <= '0; soc <= K[P_SOC0]; vp <= K[P_VP0]; temp <= K[P_TEMP0]; g <= '0;
          payload <= 1'b1; hk <= 2'd0; pend_pl <= 1'b1; pend_hk <= 2'd0; pend_t <= 17'(NINF_T);
          oc_in <= 1'b0; oc_n <= '0; oc_cleared <= 1'b0; sen_set <= 1'b0; sen_val <= K[P_SENV];
          oc_next <= (K[P_FTYPE] == 64'(F_OC)) ? konset : 17'(INF_T);
          ps <= S_OCU0;
        end
        S_OCU0, S_OCU: begin                                  // _oc_update (after reset / after actuation)
          logic end_, clr, in1, st_;
          end_ = oc_in && !payload;
          in1  = end_ ? 1'b0 : oc_in;
          clr  = oc_cleared | (end_ && K[P_OC_KIND] == 64'(OC_TRANSIENT));
          st_  = is_oc && !in1 && !clr && payload && t >= oc_next;
          oc_in      <= in1 | st_;
          oc_cleared <= clr;
          oc_n       <= oc_n + 8'(st_);
          if (st_) oc_next <= 17'(INF_T);
          if (ps == S_OCU0) ps <= S_IDLE;
          else begin li <= '0; ps <= S_NZ; end
        end
        // ---------------- observe step t (FxPlant.actuate + observe)
        S_ACT: begin
          logic due, pl_n;
          due  = t >= pend_t + kdelay;
          pl_n = due ? pend_pl : payload;
          if (!payload && pl_n && is_inter && oc_n >= 8'd1 && !oc_in) oc_next <= t + kocint;
          payload <= pl_n;
          if (due) hk <= pend_hk;
          ps <= S_OCU;
        end
        S_NZ: begin                                           // the two noise words of step t
          na <= NAW'((32'(sc_r) * NSTEP + 32'(t)) * 2 + 32'(li[0]));
          if (li == 6'd2) nw0 <= nd;
          if (li == 6'd3) begin nw1 <= nd; ps <= S_IB; end
          li <= li + 6'd1;
        end
        S_IB: begin
          logic signed [63:0] ib_n;
          ib_n  = (payload ? K[P_I_NOM] + (oc_in ? K[P_OC_DI] : 64'sd0) : 64'sd0) + ihk;
          ibus  <= ib_n;
          ib    <= ib_n - K[P_I_SA];
          bat_r <= bat_now;
          r0x   <= bat_now ? K[P_R0B] : K[P_R0N];
          ineff_r <= nw1[35];
          ps <= S_F;
        end
        S_F:    begin `MUL(dtu, KT, 20, fq, S_R0) end
        S_R0:   begin `MUL(r0x, fq, 30, r0d, S_OCV) end
        S_OCV:  begin `MUL(soc - ocv_s(oj), ocv_k(oj), 32, ocvd, S_DROP) end
        S_DROP: begin `MUL(ib, r0e, 20, drop, S_VT) end
        S_VT: begin
          logic signed [63:0] vt_n, sv_n;
          logic newly;
          vt_n  = ocv_v(oj) + ocvd - g - drop - vp;
          newly = sen_now && !sen_set;
          sv_n  = (newly && sen_val == 64'sd0) ? vt_n + K[P_GAP] : sen_val;
          sen_val <= sv_n;
          if (newly) sen_set <= 1'b1;
          vt <= sen_now ? sv_n : vt_n;                        // the voltage the sensor reports
          ps <= S_OUT;
        end
        S_OUT: begin
          logic signed [63:0] vc, ic, tc;
          vc = (vt   + 64'($signed(nw0[31:0]))  + 64'sd32768) >>> QS;
          ic = (ibus + 64'($signed(nw0[63:32])) + 64'sd32768) >>> QS;
          tc = (temp + 64'($signed(nw1[31:0]))  + 64'sd32768) >>> QS;
          obs_word  <= {10'd0, nw1[38], nw1[37:36], nw1[34:32], tc[15:0], ic[15:0], vc[15:0]};
          obs_valid <= 1'b1;
          ps <= S_IDLE;
        end
        // ---------------- command + physics, t -> t+1 (FxPlant.command + physics)
        S_CMD: begin
          logic pl;
          pl = a_ap == 2'd0;                                  // NORMAL: payload on
          pend_pl <= (pl != payload && ineff_r) ? payload : pl;
          pend_hk <= a_md;
          pend_t  <= t + 17'sd1;
          ps <= S_SOC;
        end
        S_SOC:  begin `MUL(ib, (bat_r ? K[P_KSOC_B] : K[P_KSOC_N]), 40, dsoc, S_SOCU) end
        S_SOCU: begin
          soc <= (soc - dsoc < 0) ? 64'sd0 : (soc - dsoc > ONE) ? ONE : soc - dsoc;
          ps <= S_VPA;
        end
        S_VPA:  begin `MUL(K[P_A_VP], vp, 30, va, S_VPB) end
        S_VPB:  begin `MUL(K[P_B_VP], ib, 30, vb, S_VPU) end
        S_VPU:  begin vp <= va + vb; ps <= S_X; end
        S_X:    begin `MUL(ib, ib, 24, x, S_Y) end
        S_Y:    begin `MUL(x, r0e + K[P_RP], 20, y, S_HEAT) end
        S_HEAT: begin `MUL(y, K[P_KH], 40, heat, S_COOL) end
        S_COOL: begin `MUL(temp - K[P_TAMB], K[P_KC], 40, cool, S_TU) end
        S_TU:   begin temp <= temp + heat - cool; ps <= S_G; end
        S_G:    begin `MUL(K[P_A_B], g, 30, gm, S_GU) end
        S_GU:   begin
          if (bat_r) g <= gm + K[P_C_B];
          t <= t + 17'sd1;
          ps <= S_IDLE;
        end
        default: ps <= S_IDLE;
      endcase
    end
  end
  `undef MUL
endmodule
