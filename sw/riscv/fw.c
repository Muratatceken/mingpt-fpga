/*
 * fw.c -- bare-metal RV32IM decision firmware: the soft-core baseline of H3 (WP4.5).
 *
 * Does in software what rtl/decision/decision_top.sv does in hardware, with the same observable behaviour
 * (trace words and episode hash identical to sw/decision/hw_ref.py):
 *   observation ROM -> tokenizer -> policy (POLICY 0: the integer LM/GRU of mem/decision/<model>, run by the
 *   same step() as sw/c/zoo_run.c; 1: rule; 2: FSM) -> masked argmax -> guard -> trace word + FNV hash.
 * Decision latency = rdcycle from reading the observation to the guard's applied action (as dec_cycles in
 * decision_top: the ACT token fed to the engine afterwards is not part of the decision).
 * MMIO (rtl/softcore/sc_top.sv): see the register map below.  No libc: memcpy/memset are provided here.
 * Build: scripts/sc_sim.sh (POLICY, IRQ and the model headers of sw/riscv/gen_fw.py).
 * Other cores: -DFW_PLATFORM='"<header>"' replaces the MMIO block (observation words, cycle counters, reporting)
 * and main(); sw/mbv/ uses it for MicroBlaze V.
 */
#include <stdint.h>
#include <stddef.h>
#include "dec_contract.h"

#ifndef POLICY
#define POLICY 0
#endif

#ifdef FW_PLATFORM
#include FW_PLATFORM          /* FW_OBS_LO/HI, rdcycle, rdinstret, FW_REPORT, FW_DONE, FW_DIE */
#else
/* ---------------------------------------------------------------- MMIO */
#define MMIO ((volatile uint32_t *)0x10000000u)
/* read: 0 CMD (scenario sequence number; 0xFFFFFFFF = exit), 1 BASE (first ROM word), 2 NSTEPS
   write: 4 TRACE word, 5 decision cycles, 6 DONE (episode hash), 7 EXIT, 8 cycles of the whole step (incl. ACT),
          9 instructions retired during the decision */
enum { R_CMD = 0, R_BASE = 1, R_NSTEPS = 2, W_TRACE = 4, W_DCYC = 5, W_DONE = 6, W_EXIT = 7, W_STEPCYC = 8,
       W_DINSTR = 9 };
#define OBS ((volatile uint32_t *)0x20000000u)            /* 64-bit ROM words as (low, high) pairs */
#define CMD_EXIT 0xFFFFFFFFu

void *memcpy(void *d, const void *s, size_t n) {
  uint8_t *a = d; const uint8_t *b = s;
  while (n--) *a++ = *b++;
  return d;
}
void *memset(void *d, int c, size_t n) {
  uint8_t *a = d;
  while (n--) *a++ = (uint8_t)c;
  return d;
}

static inline uint32_t rdcycle(void) {
  uint32_t c;
  __asm__ volatile("rdcycle %0" : "=r"(c));
  return c;
}
static inline uint32_t rdinstret(void) {
  uint32_t c;
  __asm__ volatile("rdinstret %0" : "=r"(c));
  return c;
}
#define FW_OBS_LO(j) OBS[2 * (j)]
#define FW_OBS_HI(j) OBS[2 * (j) + 1]
#define FW_REPORT(dc, di, c0, w) \
  do { MMIO[W_DCYC] = (dc); MMIO[W_DINSTR] = (di); MMIO[W_STEPCYC] = rdcycle() - (c0); MMIO[W_TRACE] = (w); } while (0)
#define FW_DONE(h) (MMIO[W_DONE] = (h))
#define FW_DIE() do { MMIO[W_EXIT] = 0xDEADu; for (;;) {} } while (0)
#endif

/* ---------------------------------------------------------------- engine (POLICY 0) */
#if POLICY == 0
#include "model.h"
#define ZOO_DIE(m) FW_DIE()
#define ZOO_SC_MAX M_T
#define ZOO_X_MAX 1024
#define ZOO_ACC_T int32_t
#include "../c/zoo_step.h"
static int8_t s_buf[NBUF * M_VLEN];
static int16_t s_R[M_C], s_L[M_V], s_HS16[M_VLEN];
static int32_t s_S[M_C];
static int s_hist[M_T];
static int8_t s_K[M_NL * M_T * M_KVD], s_Vc[M_NL * M_T * M_KVD];

static void engine_init(void) {
  P = M_P; V = M_V; T = M_T; NL = M_NL; C = M_C; VLEN = M_VLEN; KVD = M_KVD; TAB_W = M_TAB_W;
  PROG_DEPTH = M_PROG_DEPTH; W_DEPTH = M_W_DEPTH; PRM_DEPTH = M_PRM_DEPTH; TAB_DEPTH = M_TAB_DEPTH;
  LUT_DEPTH = M_LUT_DEPTH;
  prog = (uint64_t (*)[4])PROG_IMG; wmem = (int8_t *)W_IMG; pmem = (uint64_t *)PRM_IMG; tab = (int32_t *)TAB_IMG;
  lut = (uint8_t *)LUT_IMG;
  for (int i = 0; i < 256; i++) explut[i] = EXP_IMG[i];
  buf = (int8_t (*)[1])s_buf; R = s_R; L = s_L; S = s_S; hist = s_hist; HS16 = s_HS16; Kc = s_K; Vc = s_Vc;
}

static int decide(void) {                               /* masked argmax over the 4 actions, ties -> higher id */
  int best = 3;
  for (int a = 2; a >= 0; a--)
    if (L[a] > L[best]) best = a;
  return best;
}
#endif

/* ---------------------------------------------------------------- tokenizer, rule, FSM, guard */
static int bin_of(int code, const int16_t *e, int n) {
  int b = 0;
  for (int k = 0; k < n; k++) b += code >= e[k];
  return b;
}

static int rule_action(int vb, int ib, int tb, int inv) {
  int a = A_NORMAL;
  if (vb <= RULE_V_RESTR) a = A_KISITLI_MOD;
  if (ib >= RULE_I_OC) a = A_YUKU_KAPAT;
  if (vb <= RULE_V_SAFE || tb >= RULE_T_SAFE) a = A_GUVENLI_MOD;
  if (inv) a = A_KISITLI_MOD;
  return a;
}

static inline int imin(int a, int b) { return a < b ? a : b; }
static inline int imax(int a, int b) { return a > b ? a : b; }
static inline int iabs(int a) { return a < 0 ? -a : a; }

typedef struct {
  int ocn, ocp, swt, swdir, vref, iref, vcnt, cresp, rose, vpeak, sens, batt, vmin_on, prev_pl, prev_ib, prev_vb,
      started;
} fsm_t;
static fsm_t fsm;

static void fsm_reset(void) {
  memset(&fsm, 0, sizeof fsm);
  fsm.vmin_on = 31;
}

/* sw/decision/policies.py FSMPolicy.act (current FSM, v0 = False), one episode */
static int fsm_act(int vb, int ib, int tb, int inv, int prev_act) {
  fsm_t *s = &fsm;
  int pl = prev_act == A_NORMAL, started = s->started;
  int prev_pl = started ? s->prev_pl : pl, prev_ib = started ? s->prev_ib : ib, prev_vb = started ? s->prev_vb : vb;
  int jump = started && pl && prev_pl && !inv && ib >= prev_ib + 2;
  int oc_now = !inv && (ib >= RULE_I_OC || jump);
  int oc_rise = jump || (!inv && ib >= RULE_I_OC && prev_ib < RULE_I_OC);
  int ocn = oc_rise ? imin(s->ocn + 1, 3) : s->ocn;
  int ocp = oc_now ? 1 : s->ocp;
  int sw = started && pl != prev_pl;
  int swt = sw ? SW_WIN : s->swt, swdir = sw ? 1 - pl : s->swdir;
  int vref = sw ? prev_vb : s->vref, iref = sw ? prev_ib : s->iref;
  int vcnt = sw ? 0 : s->vcnt, cresp = sw ? 0 : s->cresp;
  int active = swt > 0 && !inv;
  if (active && iabs(ib - iref) >= 2) cresp = 1;
  if (active && iabs(vb - vref) >= 1) vcnt = imin(vcnt + 1, 3);
  int vresp = vcnt >= 2;
  int rose = (active && swdir == 1 && vb >= vref + 2) ? 1 : s->rose;
  int vpeak = (sw && pl == 0) ? imax(vb, 0) : s->vpeak;
  if (pl == 0 && !inv) vpeak = imax(vpeak, vb);
  int done = swt == 1;
  if (swt > 0) swt--;
  int sens = (done && cresp == 1 && vresp == 0) ? 1 : s->sens;
  int batt = (rose && pl == 0 && !inv && vb <= RULE_V_RESTR && vb < vpeak) ? 1 : s->batt;
  int vmin_on = (pl == 1 && !inv) ? imin(s->vmin_on, vb) : s->vmin_on;
  if (vmin_on <= RULE_V_SAFE && pl == 0 && !inv && vb <= RULE_V_RESTR) batt = 1;

  int a = A_NORMAL;
  int low_v = !inv && vb <= RULE_V_RESTR, probing = pl == 0 && swt > 0;
  if (low_v && pl == 1) a = A_YUKU_KAPAT;
  if (low_v && probing) a = A_YUKU_KAPAT;
  if (low_v && pl == 0 && swt == 0) a = A_KISITLI_MOD;
  if (ocp == 1 && !oc_now) a = ocn >= 2 ? A_KISITLI_MOD : A_NORMAL;
  if (oc_now) a = ocn >= 2 ? A_KISITLI_MOD : A_YUKU_KAPAT;
  if (sens == 1) a = imax(a, A_KISITLI_MOD);
  if (batt == 1) a = A_GUVENLI_MOD;
  if (!inv && sens == 0 && vb <= RULE_V_SAFE) a = A_GUVENLI_MOD;
  if (!inv && tb >= RULE_T_SAFE) a = A_GUVENLI_MOD;
  if (inv) a = imax(a, A_KISITLI_MOD);
  if (ocp == 1 && !oc_now) ocp = 0;

  s->ocn = ocn; s->ocp = ocp; s->swt = swt; s->swdir = swdir; s->vref = vref; s->iref = iref; s->vcnt = vcnt;
  s->cresp = cresp; s->rose = rose; s->vpeak = vpeak; s->sens = sens; s->batt = batt; s->vmin_on = vmin_on;
  s->prev_pl = pl; s->prev_ib = inv ? prev_ib : ib; s->prev_vb = inv ? prev_vb : vb; s->started = 1;
  return a;
}

static int mode_after(int a, int mode) {
  return a == A_NORMAL ? M_NORMAL : a == A_KISITLI_MOD ? M_KISITLI : a == A_GUVENLI_MOD ? M_GUVENLI : mode;
}

/* sw/decision/guard.py guard_step, scalar */
static int guard(int prop, int pv, int mode, int v, int i, int t, int vv, int iv, int tv, int gc, int *inv_count,
                 int *mode_new, int *reason) {
  if (mode > M_GUVENLI) mode = M_GUVENLI;
  int any_inv = !(vv && iv && tv);
  *inv_count = any_inv ? imin(*inv_count + 1, INV_SAT) : 0;
  int persist = *inv_count >= INV_PERSIST;
  int lim_vt = (vv && v < LIM_V) || (tv && t >= LIM_T), lim_i = iv && i >= LIM_I;
  int a = pv ? prop : (mode == M_GUVENLI ? A_GUVENLI_MOD : A_KISITLI_MOD), r = pv ? R_OK : R_TIMEOUT;
  if (lim_i && a < A_YUKU_KAPAT) { a = A_YUKU_KAPAT; r = R_LIM_I; }
  if (persist && a < A_KISITLI_MOD) { a = A_KISITLI_MOD; r = R_INVALID; }
  if (TT[mode][a] >= 0) { a = TT[mode][a]; r = R_DENY; }
  if (gc == GC_RESUME && mode == M_GUVENLI && !lim_vt && !lim_i) { a = A_KISITLI_MOD; r = R_RESUME; }
  if (lim_vt) { a = A_GUVENLI_MOD; r = R_LIM_VT; }
  if (gc == GC_FORCE_SAFE) { a = A_GUVENLI_MOD; r = R_FORCE; }
  *mode_new = mode_after(a, mode);
  *reason = r;
  return a;
}

/* ---------------------------------------------------------------- one episode */
static void episode(uint32_t base, uint32_t n) {
  int mode = M_NORMAL, inv = 0, prev = A_NORMAL;
  uint32_t h = 0x811C9DC5u;
  fsm_reset();
#if POLICY == 0
  int pos = 0;
  step(BOS, pos++);
#endif
  for (uint32_t k = 0; k < n; k++) {
    uint32_t n0 = rdinstret(), c0 = rdcycle();
    uint32_t lo = FW_OBS_LO(base + k), hi = FW_OBS_HI(base + k);
    int v = (int16_t)(lo & 0xFFFF), i = (int16_t)(lo >> 16), t = (int16_t)(hi & 0xFFFF);
    int vv = (hi >> 16) & 1, iv = (hi >> 17) & 1, tv = (hi >> 18) & 1, gc = (hi >> 19) & 3, sup = (hi >> 21) & 1;
    int tV = vv ? V_BASE + bin_of(v, EDGES_V, N_EDGES_V) : V_INV;
    int tI = iv ? I_BASE + bin_of(i, EDGES_I, N_EDGES_I) : I_INV;
    int tT = tv ? T_BASE + bin_of(t, EDGES_T, N_EDGES_T) : T_INV;
    int vb = tV == V_INV ? -1 : tV - V_BASE, ib = tI == I_INV ? -1 : tI - I_BASE, tb = tT == T_INV ? -1 : tT - T_BASE;
    int anyinv = vb < 0 || ib < 0 || tb < 0;
#if POLICY == 0
    step(tV, pos); step(tI, pos + 1); step(tT, pos + 2); step(MODE_BASE + mode, pos + 3);
    int prop = decide();
    (void)anyinv;
#elif POLICY == 1
    int prop = rule_action(vb, ib, tb, anyinv);
#else
    int prop = fsm_act(vb, ib, tb, anyinv, prev);
#endif
    int pv = !sup, m2, r;
    int a = guard(prop, pv, mode, v, i, t, vv, iv, tv, gc, &inv, &m2, &r);
    uint32_t c1 = rdcycle(), n1 = rdinstret();
#if POLICY == 0
    step(ACT_BASE + a, pos + 4);
    pos += 5;
#endif
    uint32_t w = ((uint32_t)pv << 11) | ((uint32_t)m2 << 9) | ((uint32_t)mode << 7) | ((uint32_t)r << 4) |
                 ((uint32_t)a << 2) | (uint32_t)prop;
    h = (h ^ w) * 0x01000193u;
    FW_REPORT(c1 - c0, n1 - n0, c0, w);
    prev = a;
    mode = m2;
  }
  FW_DONE(h);
}

volatile uint32_t ticks;                                /* timer interrupts taken (start.S, IRQ builds) */

#ifndef FW_PLATFORM
int main(void) {
#if POLICY == 0
  engine_init();
#endif
  uint32_t last = 0;
  for (;;) {
    uint32_t c = MMIO[R_CMD];
    if (c == CMD_EXIT) break;
    if (c == 0 || c == last) continue;
    last = c;
    episode(MMIO[R_BASE], MMIO[R_NSTEPS]);
  }
  MMIO[W_EXIT] = ticks + 1;
  for (;;) {}
}
#endif
