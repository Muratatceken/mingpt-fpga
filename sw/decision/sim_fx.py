"""Fixed-point plant (WP4.8, S7): the integer model of sim.Plant that runs on the FPGA (rtl/decision/dec_plant.sv).

FxPlant(P, bank) has the interface of sim.Plant (reset / actuate / observe / command / physics / hidden /
requirement), so episodes.run_episodes and the closed-loop metrics run on it unchanged.  Every operation is an
integer one that the RTL repeats bit for bit: additions, comparisons and rounded products
    mulsh(a, b, s) = (a*b + 2^(s-1)) >> s          (64-bit product, arithmetic shift)
with per-episode constants computed once from the float parameters (exp, reciprocals) -> the scenario ROM.

Units (16 fraction bits below the sensor code, so a code is (x + 2^15) >> 16):
    V, vp, dVf   mV / 2^16          I            mA / 2^16          T   0.1 C / 2^16
    SoC          Q30                resistances  Ohm, Q20
Physics as sim.Plant (step 1 s):
    I_b  = payload*(I_nom + dI_oc) + I_hk[mode] - I_sa
    R0   = R0x*(1 + 0.01*max(0, 25 - T))                    (R0x = r0 or r0*bat_r0m after the BAT onset)
    V    = OCV(SoC) - dVf - I_b*R0 - vp                     (OCV: 12-point table, linear segments)
    SoC' = clip(SoC - I_b*k_soc)    vp' = a*vp + (1-a)*rp*I_b    T' = T + I_b^2*(R0+rp)*k_h - (T-T_amb)*k_c
    dVf  = A*(1 - exp(-dt/tau)) as the recursion g' = e*g + (1-e)*A from the onset
Sensor noise, dropouts and failed switch commands come from the episode's noise bank (pre-computed, ROM).
"""
import numpy as np

from contract import MODE_HK, NORMAL
from sim import F_BAT, F_OC, F_SEN, OC_INTERMITTENT, OC_TRANSIENT, OCV_SOC, OCV_V

QS = 16                                   # fraction bits below the sensor code
V1 = 1000 << QS                           # one volt / ampere in mV/2^16 (mA/2^16)
T1 = 10 << QS                             # one degree C in 0.1 C/2^16
ONE = 1 << 30                             # SoC = 1 (Q30)
INF_T, NINF_T = 32767, -32768             # "never" / "always due" step stamps (17-bit signed in the RTL)
T25 = 25 * T1                             # 25 C
KT = round(0.01 * ONE / T1 * (1 << 20))   # 0.01/C as Q30 per T unit, scaled 2^20 (= 16.384 * 2^20)

# OCV table: breakpoints (Q30), voltages (V unit), segment slopes (V unit per Q30 unit, scaled 2^32)
OCV_SQ = [round(s * ONE) for s in OCV_SOC]
OCV_VQ = [round(v * V1) for v in OCV_V]
OCV_K = [((OCV_VQ[j + 1] - OCV_VQ[j]) * (1 << 33) + (OCV_SQ[j + 1] - OCV_SQ[j])) // (2 * (OCV_SQ[j + 1] - OCV_SQ[j]))
         for j in range(len(OCV_SQ) - 1)]

# scenario ROM: one 64-bit word per constant, in this order (rtl/decision/dec_plant.sv reads them by index)
KEYS = ["SOC0", "VP0", "TEMP0", "I_NOM", "OC_DI", "I_HK0", "I_HK1", "I_HK2", "I_SA", "R0N", "R0B", "RP", "A_VP",
        "B_VP", "KSOC_N", "KSOC_B", "KH", "KC", "TAMB", "A_B", "C_B", "SENV", "GAP", "FTYPE", "OC_KIND", "DELAY",
        "ONSET", "OC_INT"]
NPAR = 32                                 # ROM words per scenario (KEYS padded)


def mulsh(a, b, s):
    a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
    assert (np.abs(a.astype(np.float64)) * np.abs(b.astype(np.float64))).max(initial=0.0) < 2.0 ** 62, "product range"
    return (a * b + (1 << (s - 1))) >> s


def ocv_fx(soc):
    soc = np.asarray(soc, dtype=np.int64)
    j = np.zeros_like(soc)
    for m in range(1, len(OCV_SQ) - 1):
        j += soc >= OCV_SQ[m]
    s0, v0, k = (np.asarray(tab, dtype=np.int64)[j] for tab in (OCV_SQ, OCV_VQ, OCV_K))
    return v0 + mulsh(soc - s0, k, 32)


def rnd(x):
    return np.rint(np.asarray(x, dtype=np.float64)).astype(np.int64)


def constants(P):
    """per-episode integer constants (the scenario ROM) from the float parameters of sim.sample_params."""
    f = {k: np.asarray(v, dtype=np.float64) for k, v in P.items()}
    a_vp, e_b = np.exp(-1.0 / f["tau_p"]), np.exp(-1.0 / f["bat_tau"])
    ib0 = f["i_nom"] + f["i_hk"] * MODE_HK[0] - f["i_sa"]              # reset: payload on, mode NORMAL, no OC
    K = dict(
        SOC0=rnd(f["soc0"] * ONE), VP0=rnd(f["rp"] * ib0 * V1),
        TEMP0=rnd((f["tamb"] + ib0 ** 2 * (f["r0"] + f["rp"]) * f["rth"]) * T1),
        I_NOM=rnd(f["i_nom"] * V1), OC_DI=rnd(f["oc_dI"] * V1),
        I_HK0=rnd(f["i_hk"] * MODE_HK[0] * V1), I_HK1=rnd(f["i_hk"] * MODE_HK[1] * V1),
        I_HK2=rnd(f["i_hk"] * MODE_HK[2] * V1), I_SA=rnd(f["i_sa"] * V1),
        R0N=rnd(f["r0"] * 2 ** 20), R0B=rnd(f["r0"] * f["bat_r0m"] * 2 ** 20), RP=rnd(f["rp"] * 2 ** 20),
        A_VP=rnd(a_vp * ONE), B_VP=rnd((1.0 - a_vp) * f["rp"] * ONE),
        KSOC_N=rnd(2.0 ** 70 / (3600.0 * f["q_ah"] * V1)),
        KSOC_B=rnd(2.0 ** 70 / (3600.0 * f["q_ah"] * f["bat_qm"] * V1)),
        KH=rnd(T1 / (1e6 * 2.0 ** (2 * QS - 24) * f["cth"]) * 2.0 ** 40),
        KC=rnd(2.0 ** 40 / (f["rth"] * f["cth"])), TAMB=rnd(f["tamb"] * T1),
        A_B=rnd(e_b * ONE), C_B=rnd((1.0 - e_b) * f["bat_A"] * V1),
        SENV=rnd(f["sen_value"] * V1), GAP=rnd(f.get("sen_gap", np.zeros_like(f["soc0"])) * V1),
        FTYPE=np.asarray(P["ftype"], dtype=np.int64), OC_KIND=np.asarray(P["oc_kind"], dtype=np.int64),
        DELAY=np.asarray(P["delay"], dtype=np.int64), ONSET=np.asarray(P["f_onset"], dtype=np.int64),
        OC_INT=np.asarray(P["oc_interval"], dtype=np.int64))
    assert list(K) == KEYS
    return K


def noise_tables(P, bank, src, N):
    """per (episode, step): sensor noise in V/I/T units, valid flags, failed-switch flag (from the noise bank)."""
    from contract import C
    sig = C["noise"]
    lv = np.asarray(P["noise"]).astype(int)
    sv, si, st, pd = (np.array([sig["low"][k], sig["high"][k]], float)[lv] for k in ("V_mV", "I_mA", "T_dC", "dropout"))
    zs = (slice(None), slice(0, N))
    nv = rnd(sv[:, None] * bank.zv[src][zs] * (1 << QS))
    ni = rnd(si[:, None] * bank.zi[src][zs] * (1 << QS))
    nt = rnd(st[:, None] * bank.zt[src][zs] * (1 << QS))
    u = bank.udrop[src][:, :N]
    valid = u >= pd[:, None, None]
    ineff = bank.uineff[src][:, :N] < np.asarray(P["p_ineff"], float)[:, None]
    return dict(nv=nv, ni=ni, nt=nt, vv=valid[..., 0], iv=valid[..., 1], tv=valid[..., 2], ineff=ineff)


class FxPlant:
    STEPS = 256                                     # noise table length (>= episode steps)

    def __init__(self, P, bank, src=None):
        self.P = {k: np.asarray(v).copy() for k, v in P.items()}
        self.B = len(self.P["soc0"])
        self.src = np.arange(self.B) if src is None else np.asarray(src)
        self.K = constants(self.P)
        self.Nz = min(self.STEPS, bank.T)
        self.Z = noise_tables(self.P, bank, self.src, self.Nz)
        self.reset()

    def reset(self):
        K, B = self.K, self.B
        self.t = 0
        self.soc, self.vp, self.temp = K["SOC0"].copy(), K["VP0"].copy(), K["TEMP0"].copy()
        self.g = np.zeros(B, dtype=np.int64)                         # dVf (BAT ramp)
        self.payload = np.ones(B, dtype=np.int64)
        self.hk = np.zeros(B, dtype=np.int64)                        # housekeeping mode index
        self.pend_pl = np.ones(B, dtype=np.int64)
        self.pend_hk = np.zeros(B, dtype=np.int64)
        self.pend_t = np.full(B, NINF_T, dtype=np.int64)
        self.oc_in = np.zeros(B, dtype=bool)
        self.oc_n = np.zeros(B, dtype=np.int64)
        self.oc_next = np.where(K["FTYPE"] == F_OC, K["ONSET"], INF_T).astype(np.int64)
        self.oc_cleared = np.zeros(B, dtype=bool)
        self.sen_set = np.zeros(B, dtype=bool)
        self.sen_val = K["SENV"].copy()
        self._oc_update()

    # ------------------------------------------------------------ helpers (integer)
    def bat_on(self, t=None):
        t = self.t if t is None else t
        return (self.K["FTYPE"] == F_BAT) & (t >= self.K["ONSET"])

    def i_bus(self):
        K = self.K
        extra = np.where(self.oc_in & (self.payload == 1), K["OC_DI"], 0)
        ihk = np.choose(self.hk, [K["I_HK0"], K["I_HK1"], K["I_HK2"]])
        return self.payload * (K["I_NOM"] + extra) + ihk

    def r0_eff(self):
        K = self.K
        r0x = np.where(self.bat_on(), K["R0B"], K["R0N"])
        f = mulsh(np.maximum(T25 - self.temp, 0), KT, 20)
        return r0x + mulsh(r0x, f, 30)

    def v_true_fx(self):
        ib = self.i_bus() - self.K["I_SA"]
        return ocv_fx(self.soc) - self.g - mulsh(ib, self.r0_eff(), 20) - self.vp

    def _oc_update(self):
        K, t = self.K, self.t
        is_oc = K["FTYPE"] == F_OC
        end = self.oc_in & (self.payload == 0)
        self.oc_in = np.where(end, False, self.oc_in)
        self.oc_cleared |= end & (K["OC_KIND"] == OC_TRANSIENT)
        start = is_oc & ~self.oc_in & ~self.oc_cleared & (self.payload == 1) & (t >= self.oc_next)
        self.oc_in = self.oc_in | start
        self.oc_n = self.oc_n + start
        self.oc_next = np.where(start, INF_T, self.oc_next)

    # ------------------------------------------------------------ the step protocol (as sim.Plant)
    def actuate(self):
        K = self.K
        due = self.t >= self.pend_t + K["DELAY"]
        was_off = self.payload == 0
        self.payload = np.where(due, self.pend_pl, self.payload)
        self.hk = np.where(due, self.pend_hk, self.hk)
        turned_on = was_off & (self.payload == 1)
        inter = (K["FTYPE"] == F_OC) & (K["OC_KIND"] == OC_INTERMITTENT) & (self.oc_n >= 1)
        self.oc_next = np.where(turned_on & inter & ~self.oc_in, self.t + K["OC_INT"], self.oc_next)
        self._oc_update()

    def observe(self):
        K, t, Z = self.K, self.t, self.Z
        assert t < self.Nz, "episode longer than the noise table"
        vt = self.v_true_fx()
        sen_now = (K["FTYPE"] == F_SEN) & (t >= K["ONSET"])
        newly = sen_now & ~self.sen_set
        self.sen_val = np.where(newly & (self.sen_val == 0), vt + K["GAP"], self.sen_val)
        self.sen_set |= newly
        v_read = np.where(sen_now, self.sen_val, vt)
        h = 1 << (QS - 1)
        v = (v_read + Z["nv"][:, t] + h) >> QS
        i = (self.i_bus() + Z["ni"][:, t] + h) >> QS
        tc = (self.temp + Z["nt"][:, t] + h) >> QS
        return v, i, tc, Z["vv"][:, t].copy(), Z["iv"][:, t].copy(), Z["tv"][:, t].copy()

    def command(self, applied, mode_new):
        pl = (np.asarray(applied) == NORMAL).astype(np.int64)
        fail = (pl != self.payload) & self.Z["ineff"][:, self.t]
        self.pend_pl = np.where(fail, self.payload, pl)
        self.pend_hk = np.asarray(mode_new, dtype=np.int64).copy()
        self.pend_t = np.full(self.B, self.t + 1, dtype=np.int64)

    def physics(self):
        K = self.K
        ib = self.i_bus() - K["I_SA"]
        bat = self.bat_on()
        r0 = self.r0_eff()
        ksoc = np.where(bat, K["KSOC_B"], K["KSOC_N"])
        self.soc = np.clip(self.soc - mulsh(ib, ksoc, 40), 0, ONE)
        self.vp = mulsh(K["A_VP"], self.vp, 30) + mulsh(K["B_VP"], ib, 30)
        heat = mulsh(mulsh(mulsh(ib, ib, 24), r0 + K["RP"], 20), K["KH"], 40)
        cool = mulsh(self.temp - K["TAMB"], K["KC"], 40)
        self.temp = self.temp + heat - cool
        self.g = np.where(bat, mulsh(K["A_B"], self.g, 30) + K["C_B"], self.g)
        self.t += 1

    # ------------------------------------------------------------ hidden information (float units, for the costs)
    def hidden(self):
        return dict(v_true=self.v_true_fx() / V1, i_bus=self.i_bus() / V1, temp=self.temp / T1, soc=self.soc / ONE,
                    payload=self.payload.copy(), oc_in=self.oc_in.copy(), oc_n=self.oc_n.copy())

    def requirement(self, grace):
        K, t = self.K, self.t
        act = t >= K["ONSET"] + grace
        req_mode = np.zeros(self.B, dtype=np.int64)
        req_mode = np.where(act & (K["FTYPE"] == F_SEN), 1, req_mode)
        req_mode = np.where((K["FTYPE"] == F_OC) & (K["OC_KIND"] == OC_INTERMITTENT) & (self.oc_n >= 1) & act, 1,
                            req_mode)
        req_mode = np.where(act & (K["FTYPE"] == F_BAT), 2, req_mode)
        req_off = (req_mode >= 1) | self.oc_in
        return req_mode, req_off


# ---------------------------------------------------------------- ROM images for rtl/decision/dec_plant.sv
def rom_params(K, idx):
    """64-bit words (two's complement), NPAR per scenario."""
    out = []
    for b in idx:
        w = [int(K[k][b]) & ((1 << 64) - 1) for k in KEYS]
        out += w + [0] * (NPAR - len(w))
    return out


def rom_noise(Z, idx, N, gc=None, sup=None):
    """two 64-bit words per step: {ni[31:0], nv[31:0]}, {flags, nt[31:0]} with flags = [32] vv [33] iv [34] tv
    [35] ineff [37:36] ground command [38] suppress."""
    out = []
    m32 = (1 << 32) - 1
    for j, b in enumerate(idx):
        for t in range(N):
            out.append(((int(Z["ni"][b, t]) & m32) << 32) | (int(Z["nv"][b, t]) & m32))
            fl = int(Z["vv"][b, t]) | (int(Z["iv"][b, t]) << 1) | (int(Z["tv"][b, t]) << 2) | (int(Z["ineff"][b, t]) << 3)
            fl |= (0 if gc is None else int(gc[j, t])) << 4
            fl |= (0 if sup is None else int(sup[j, t])) << 6
            out.append((fl << 32) | (int(Z["nt"][b, t]) & m32))
    return out


def pkg_sv():
    """SystemVerilog package with the OCV table and unit constants (rtl/decision/dec_plant_pkg.sv)."""
    n = len(OCV_SQ)

    def fn(name, vals):
        body = " ".join(f"{j}: return {'-' if v < 0 else ''}64'sd{abs(v)};" for j, v in enumerate(vals))
        return [f"  function automatic logic signed [63:0] {name}(input logic [3:0] j);",
                f"    case (j) {body} default: return '0; endcase", "  endfunction"]

    L = ["// GENERATED by sw/decision/sim_fx.py (python3 sim_fx.py pkg) -- do not edit", "package dec_plant_pkg;",
         f"  localparam int QS = {QS};", f"  localparam logic signed [63:0] ONE = 64'sd{ONE};",
         f"  localparam logic signed [63:0] T25 = 64'sd{T25};", f"  localparam logic signed [63:0] KT = 64'sd{KT};",
         f"  localparam int INF_T = {INF_T};", f"  localparam int NINF_T = {NINF_T};",
         f"  localparam int NPAR = {NPAR};", f"  localparam int NOCV = {n};"]
    L += fn("ocv_s", OCV_SQ) + fn("ocv_v", OCV_VQ) + fn("ocv_k", OCV_K)
    for i, k in enumerate(KEYS):
        L.append(f"  localparam int P_{k} = {i};")
    L += ["endpackage", ""]
    return "\n".join(L)


if __name__ == "__main__":
    import os
    import sys
    from contract import ROOT
    if len(sys.argv) > 1 and sys.argv[1] == "pkg":
        p = os.path.join(ROOT, "rtl", "decision", "dec_plant_pkg.sv")
        open(p, "w").write(pkg_sv())
        print(p)
