/*
 * zoo_step.h -- one decode step of the microcoded zoo engine (integer specification of sw/zoo/quant.py:IntRunner,
 * the same semantics as rtl/zoo/zoo_core.sv).  Shared by the desktop simulator sw/c/zoo_run.c and the bare-metal
 * RV32IM decision firmware sw/riscv/fw.c (soft-core baseline, H3).
 * The includer provides: stdint/string, ZOO_DIE(msg) and the model dimensions/arrays below (set before step()).
 * ZOO_SC_MAX: attention scratch length (>= the longest attention window); default 4096.
 */
#ifndef ZOO_STEP_H
#define ZOO_STEP_H
#ifndef ZOO_SC_MAX
#define ZOO_SC_MAX 4096
#endif
#ifndef ZOO_X_MAX                 /* GEMV input vector length */
#define ZOO_X_MAX 65536
#endif
#ifndef ZOO_ACC_T                 /* GEMV accumulator: the engine accumulates in INT32 (overflow is asserted in */
#define ZOO_ACC_T int64_t         /* quant.py and the RTL), so int32_t is exact; 32-bit CPUs use it (sw/riscv) */
#endif
enum { OP_END, OP_EMB16, OP_EMB8, OP_EMBWIN, OP_TABLOGIT, OP_HRESET, OP_NORM, OP_GEMV, OP_ROPE,
       OP_KVSTORE, OP_ATTN, OP_MUL, OP_GRUUPD, OP_COPY, OP_REQ, OP_BOW };
enum { B_HS = 10, B_R = 14, B_L = 15 };
enum { M_O8, M_RADD, M_LUT, M_LOGIT };
#define NBUF 11

/* ------------------------------------------------------------------ model */
static int P, V, T, NL, C, VLEN, KVD, TAB_W, PROG_DEPTH, W_DEPTH, PRM_DEPTH, TAB_DEPTH, LUT_DEPTH;
static uint64_t (*prog)[4];      /* 256-bit instructions as four 64-bit limbs, limb 0 = bits 63:0 */
static int8_t *wmem;             /* W_DEPTH words of P bytes (lane p = output p of a block) */
static uint64_t *pmem;
static int32_t *tab;
static uint8_t *lut;
static uint16_t explut[256];

/* ------------------------------------------------------------------ state */
static int8_t (*buf)[1];         /* NBUF x VLEN, accessed through B() */
static int16_t *R, *L;
static int8_t *Kc, *Vc;          /* NL x T x KVD */
static int32_t *S;
static int *hist;
static int16_t *HS16;            /* 16-bit GRU state (hs16 mode) */
#define B(b, i) (((int8_t *)buf)[(size_t)(b) * VLEN + (i)])

/* ------------------------------------------------------------------ arithmetic */
static inline int64_t sat(int64_t v, int bits) {
  int64_t hi = (1LL << (bits - 1)) - 1, lo = -(1LL << (bits - 1));
  return v > hi ? hi : v < lo ? lo : v;
}
static inline int64_t rq(int64_t acc, int64_t m0, int sh, int bits) {
  return sat((acc * m0 + (1LL << (sh - 1))) >> sh, bits);
}
static uint64_t isqrt64(uint64_t n) {                 /* floor(sqrt(n)), exact */
  uint64_t r = 0, bit = 1ULL << 62;
  while (bit > n) bit >>= 2;
  while (bit) {
    if (n >= r + bit) { n -= r + bit; r = (r >> 1) + bit; } else r >>= 1;
    bit >>= 2;
  }
  return r;
}
static int bitlen(uint64_t v) { int n = 0; while (v) { n++; v >>= 1; } return n; }

static inline uint64_t field(const uint64_t *w, int off, int n) {
  uint64_t lo = w[off / 64] >> (off % 64);
  if (off % 64 + n > 64) lo |= w[off / 64 + 1] << (64 - off % 64);
  return n == 64 ? lo : lo & ((1ULL << n) - 1);
}

/* ------------------------------------------------------------------ one decode step */
static void step(int tok, int t) {
  int tm = t % T;                /* ring row of this position */
  hist[tm] = tok;
  for (int pc = 0; pc < PROG_DEPTH; pc++) {
    const uint64_t *w = prog[pc];
    int op = (int)field(w, 0, 8), dst = (int)field(w, 8, 4), s0 = (int)field(w, 12, 4), s1 = (int)field(w, 16, 4);
    int mode = (int)field(w, 20, 4), aux = (int)field(w, 24, 8);
    int n0 = (int)field(w, 32, 16), n1 = (int)field(w, 48, 16), n2 = (int)field(w, 64, 16), n3 = (int)field(w, 80, 16);
    int64_t b0 = (int64_t)field(w, 96, 32), b1 = (int64_t)field(w, 128, 32);
    uint64_t k64 = field(w, 160, 64), e32 = field(w, 224, 32);
    switch (op) {
    case OP_END: return;
    case OP_EMB16:
      for (int c = 0; c < n0; c++)
        R[c] = (int16_t)sat((int64_t)tab[b0 + (int64_t)tok * n0 + c] + ((mode & 1) ? tab[b1 + (int64_t)tm * n0 + c] : 0), 16);
      if ((mode & 1) && t >= T) ZOO_DIE("learned position embedding beyond the context");
      break;
    case OP_EMB8:
      for (int c = 0; c < n0; c++) B(dst, c) = (int8_t)tab[b0 + (int64_t)tok * n0 + c];
      break;
    case OP_EMBWIN:
      for (int j = 0; j < n1; j++) {
        int row = t >= j ? hist[(t - j) % T] : n2;
        for (int c = 0; c < n0; c++) B(dst, j * n0 + c) = (int8_t)tab[b0 + (int64_t)row * n0 + c];
      }
      break;
    case OP_TABLOGIT:
      for (int v = 0; v < n0; v++) L[v] = (int16_t)tab[b0 + (int64_t)tok * n0 + v];
      break;
    case OP_HRESET:
      if (t == 0) for (int i = 0; i < n0; i++) {
        B(B_HS, i) = (int8_t)tab[b0 + i];
        if (mode & 1) HS16[i] = (int16_t)(tab[b0 + i] * 256);
      }
      break;
    case OP_NORM: {
      int ln = mode & 1, src16 = mode & 2, dst16 = mode & 4, n = n0, shift = aux;
      uint64_t K = k64, E = e32;
      for (int seg = 0; seg < n1; seg++) {
        int base = seg * n;
        int64_t s = 0, sq = 0;
        for (int j = 0; j < n; j++) {
          int64_t x = src16 ? R[base + j] : B(s0, base + j);
          s += x; sq += x * x;
        }
        uint64_t Q = ln ? (uint64_t)n * ((uint64_t)n * (uint64_t)sq - (uint64_t)(s * s)) + E : (uint64_t)sq + E;
        int bl = bitlen(Q), k = bl < 40 ? (40 - bl) / 2 : 0;
        uint64_t rt = isqrt64(Q << (2 * k)), inv = (K << k) / rt;
        for (int j = 0; j < n; j++) {
          int64_t x = src16 ? R[base + j] : B(s0, base + j);
          int64_t d = ln ? (int64_t)n * x - s : x;
          int64_t y = (d * (int64_t)inv + (1LL << (shift - 1))) >> shift;
          if (dst16) R[base + j] = (int16_t)sat(y, 16);
          else B(dst, base + j) = (int8_t)sat(y, 8);
        }
      }
      break;
    }
    case OP_GEMV: {
      int nin = n0 + n1, nblk = n2 / P;
      static int8_t x[ZOO_X_MAX];
      for (int i = 0; i < n0; i++) x[i] = B(s0, i);
      for (int i = 0; i < n1; i++) x[n0 + i] = B(s1, i);
      for (int ob = 0; ob < nblk; ob++) {
        const int8_t *wp = wmem + ((size_t)b0 + (size_t)ob * nin) * P;   /* block ob: nin words of P lanes */
        ZOO_ACC_T acc[64] = {0};
        int pmax = n3 - ob * P < P ? n3 - ob * P : P;     /* lanes past n3 are padding: not computed */
        if ((P & 3) == 0) {
          /* four lanes at a time, accumulators in registers (integer sums: any order gives the same bits) */
          for (int p = 0; p < pmax; p += 4) {
            ZOO_ACC_T a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            const int8_t *w = wp + p;
            for (int i = 0; i < nin; i++, w += P) {
              ZOO_ACC_T xi = x[i];
              a0 += w[0] * xi; a1 += w[1] * xi; a2 += w[2] * xi; a3 += w[3] * xi;
            }
            acc[p] = a0; acc[p + 1] = a1; acc[p + 2] = a2; acc[p + 3] = a3;
          }
        } else {
          for (int i = 0; i < nin; i++) {
            ZOO_ACC_T xi = x[i];
            for (int p = 0; p < pmax; p++) acc[p] += wp[(size_t)i * P + p] * xi;
          }
        }
        for (int p = 0; p < P; p++) {
          int o = ob * P + p;
          if (o >= n3) continue;
          uint64_t pr = pmem[b1 + o];
          int64_t a = (int64_t)acc[p] + (int32_t)(pr >> 32);
          int64_t m0 = (pr >> 16) & 0xFFFF;
          int sh = (int)(pr & 0x3F);
          switch (mode) {
          case M_O8:    B(dst, o) = (int8_t)rq(a, m0, sh, 8); break;
          case M_RADD:  R[o] = (int16_t)sat(R[o] + rq(a, m0, sh, 16), 16); break;
          case M_LUT:   B(dst, o) = (int8_t)lut[aux * 256 + ((uint8_t)rq(a, m0, sh, 8))]; break;
          default:      L[o] = (int16_t)rq(a, m0, sh, 16); break;
          }
        }
      }
      break;
    }
    case OP_ROPE: {
      int nh = n0, dh = n1, hd = dh / 2, half = mode & 1;
      for (int h = 0; h < nh; h++) {
        int8_t orig[64];
        memcpy(orig, &B(s0, h * dh), dh);
        for (int i = 0; i < hd; i++) {
          int64_t c = tab[b0 + (int64_t)tm * hd + i], s = tab[b1 + (int64_t)tm * hd + i];
          int i1 = half ? i : 2 * i, i2 = half ? i + hd : 2 * i + 1;
          int64_t a = orig[i1], b = orig[i2], y1, y2;
          if (half) { y1 = (a * c + b * s + 8192) >> 14; y2 = (-a * s + b * c + 8192) >> 14; }
          else      { y1 = (a * c - b * s + 8192) >> 14; y2 = (a * s + b * c + 8192) >> 14; }
          B(dst, h * dh + i1) = (int8_t)sat(y1, 8);
          B(dst, h * dh + i2) = (int8_t)sat(y2, 8);
        }
      }
      break;
    }
    case OP_KVSTORE:
      memcpy(Kc + ((size_t)aux * T + tm) * KVD, &B(s0, 0), n0);
      memcpy(Vc + ((size_t)aux * T + tm) * KVD, &B(s1, 0), n0);
      break;
    case OP_ATTN: {
      int nh = n0, dh = n2, rep = n3, F = (int)(k64 & 0x3F);
      int64_t cexp = b1 & 0xFFFF;
      int win = (int)e32, j0 = (win && t >= win) ? t - win + 1 : 0;     /* absolute rows j0..t */
      if (!win && t >= T) ZOO_DIE("unbanded attention beyond the context");
      static int64_t sc[ZOO_SC_MAX];
      static uint32_t e[ZOO_SC_MAX];
      for (int h = 0; h < nh; h++) {
        int kv = h / rep;
        const int8_t *q = &B(s0, h * dh);
        int64_t m = 0;
        for (int j = j0; j <= t; j++) {
          const int8_t *kr = Kc + ((size_t)aux * T + j % T) * KVD + kv * dh;
          int64_t s = 0;
          for (int d = 0; d < dh; d++) s += (int64_t)q[d] * kr[d];
          sc[j - j0] = s;
          if (j == j0 || s > m) m = s;
        }
        uint64_t E = 0;
        int64_t A[64] = {0};
        for (int j = j0; j <= t; j++) {
          uint64_t u = (uint64_t)(m - sc[j - j0]) * (uint64_t)cexp, nn = u >> F, kk = (u >> (F - 8)) & 0xFF;
          uint32_t ej = nn > 15 ? 0 : (uint32_t)(explut[kk] >> nn);
          e[j - j0] = ej;
          E += ej;
          const int8_t *vr = Vc + ((size_t)aux * T + j % T) * KVD + kv * dh;
          for (int d = 0; d < dh; d++) A[d] += (int64_t)ej * vr[d];
        }
        int64_t Rc = (int64_t)((1ULL << 32) / E);
        for (int d = 0; d < dh; d++) B(dst, h * dh + d) = (int8_t)sat((A[d] * Rc + (1LL << 31)) >> 32, 8);
      }
      break;
    }
    case OP_MUL: {
      int64_t m0 = (k64 >> 8) & 0xFFFF;
      int sh = (int)(k64 & 0x3F);
      for (int i = 0; i < n0; i++) B(dst, i) = (int8_t)rq((int64_t)B(s0, i) * B(s1, i), m0, sh, 8);
      break;
    }
    case OP_GRUUPD:
      for (int i = 0; i < n0; i++) {
        int64_t z = B(s0, i), hb = B(s1, i), h = B(B_HS, i);
        if (mode & 1) {                                  /* 16-bit state, rounded INT8 view */
          int64_t h16 = sat(HS16[i] + ((z * (hb * 256 - HS16[i]) + 64) >> 7), 16);
          HS16[i] = (int16_t)h16;
          B(B_HS, i) = (int8_t)sat((h16 + 128) >> 8, 8);
        } else
          B(B_HS, i) = (int8_t)sat(h + ((z * (hb - h) + 64) >> 7), 8);
      }
      break;
    case OP_COPY:
      for (int i = 0; i < n0; i++) B(dst, i) = B(s0, i);
      break;
    case OP_REQ: {
      int64_t m0 = (k64 >> 8) & 0xFFFF;
      int sh = (int)(k64 & 0x3F);
      for (int i = 0; i < n0; i++) B(dst, i) = (int8_t)rq(R[i], m0, sh, 8);
      break;
    }
    case OP_BOW: {
      if (t >= T) ZOO_DIE("bag of words beyond the context");
      int64_t rcp = ((int64_t)tab[b0 + 2 * t] << 16) | (tab[b0 + 2 * t + 1] & 0xFFFF);  /* two 16-bit words */
      for (int c = 0; c < n0; c++) {
        S[c] = (t == 0 ? 0 : S[c]) + R[c];
        int64_t avg = ((int64_t)S[c] * rcp + (1LL << 19)) >> 20;
        R[c] = (int16_t)sat(R[c] + avg, 16);
      }
      break;
    }
    default: ZOO_DIE("unknown opcode");
    }
  }
}
#endif
