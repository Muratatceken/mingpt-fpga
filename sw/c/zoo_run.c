/*
 * zoo_run.c -- instruction-set simulator of the microcoded zoo engine in plain C99.
 *
 * Executes the same microcode program and memory images as rtl/zoo/zoo_core.sv
 * (mem/zoo/<model>/: prog.mem weights.mem params.mem tables.mem luts.mem exp.mem
 * zoo_pkg.sv) with the same integer semantics as sw/zoo/quant.py:IntRunner.
 * Uses: (1) a third, independent implementation of the integer specification
 * (checked against the golden vectors tv.txt), (2) the CPU baseline: the same
 * integer work on the PYNQ-Z2's ARM Cortex-A9 or on a desktop CPU.
 *
 *   cc -O3 -o zoo_run zoo_run.c
 *   ./zoo_run mem/zoo/gpt2                 check every logit of tv.txt, then time it
 *   ./zoo_run mem/zoo/stories260k --gen 200   greedy generation from BOS (token 1)
 *   ./zoo_run mem/decision/lm_s0 --tv build/decision/long/lm_s0_tv.txt   other golden vectors (e.g. > T tokens)
 * Assumes arithmetic right shift of negative integers (gcc/clang on ARM and x86).
 * Positions: step(tok, t) takes the absolute stream position t.  Banded models (ATTN e32 = window > 0) keep
 * the KV cache as a ring of T rows (row t mod T) and read the last `window` rows; RoPE uses row t mod T (the
 * periodic table has T rows), so the stream may grow past T.  Unbanded models need t < T.
 * GRU with mode bit 0 on HRESET / GRUUPD: 16-bit recurrent state (Q0.15), the GEMVs read its rounded INT8 view.
 */
#define _POSIX_C_SOURCE 200809L   /* clock_gettime with -std=c99 on glibc (PYNQ Linux) */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void die(const char *m, const char *a) { fprintf(stderr, "zoo_run: %s %s\n", m, a ? a : ""); exit(2); }
#define ZOO_DIE(m) die(m, NULL)
#include "zoo_step.h"

static FILE *open_in(const char *dir, const char *f) {
  char p[1024];
  snprintf(p, sizeof p, "%s/%s", dir, f);
  FILE *fp = fopen(p, "r");
  if (!fp) die("cannot open", p);
  return fp;
}

static int pkg_int(const char *dir, const char *key) {
  FILE *fp = open_in(dir, "zoo_pkg.sv");
  char line[512], name[128];
  int v;
  while (fgets(line, sizeof line, fp))
    if (sscanf(line, " localparam int %127s = %d;", name, &v) == 2 && !strcmp(name, key)) { fclose(fp); return v; }
  fclose(fp);
  die("missing parameter", key);
  return 0;
}

/* read n hex words of `bits` bits; returns limbs (bits <= 64) */
static void read_hex64(const char *dir, const char *f, uint64_t *dst, int n) {
  FILE *fp = open_in(dir, f);
  char s[128];
  for (int i = 0; i < n; i++) {
    if (fscanf(fp, "%127s", s) != 1) die("short file", f);
    dst[i] = strtoull(s, NULL, 16);
  }
  fclose(fp);
}

static void load(const char *dir) {
  P = pkg_int(dir, "P"); V = pkg_int(dir, "V"); T = pkg_int(dir, "T"); NL = pkg_int(dir, "NL");
  C = pkg_int(dir, "C"); VLEN = pkg_int(dir, "VLEN"); KVD = pkg_int(dir, "KVD"); TAB_W = pkg_int(dir, "TAB_W");
  PROG_DEPTH = pkg_int(dir, "PROG_DEPTH"); W_DEPTH = pkg_int(dir, "W_DEPTH"); PRM_DEPTH = pkg_int(dir, "PRM_DEPTH");
  TAB_DEPTH = pkg_int(dir, "TAB_DEPTH"); LUT_DEPTH = pkg_int(dir, "LUT_DEPTH");
  if (P < 8 || P > 64 || (P & (P - 1))) die("P must be a power of two in [8, 64]", NULL);

  prog = calloc(PROG_DEPTH, sizeof *prog);
  FILE *fp = open_in(dir, "prog.mem");
  char s[128];
  for (int i = 0; i < PROG_DEPTH; i++) {
    if (fscanf(fp, "%127s", s) != 1 || strlen(s) != 64) die("bad prog.mem", NULL);
    for (int l = 0; l < 4; l++) {               /* most significant limb first in the text */
      char part[17];
      memcpy(part, s + 16 * (3 - l), 16);
      part[16] = 0;
      prog[i][l] = strtoull(part, NULL, 16);
    }
  }
  fclose(fp);
  wmem = calloc((size_t)W_DEPTH * P, 1);
  fp = open_in(dir, "weights.mem");
  char ws[160];
  for (int i = 0; i < W_DEPTH; i++) {               /* 2P hex digits, lane 0 = least significant byte */
    if (fscanf(fp, "%159s", ws) != 1 || (int)strlen(ws) != 2 * P) die("bad weights.mem", NULL);
    for (int p = 0; p < P; p++) {
      char byte[3] = {ws[2 * (P - 1 - p)], ws[2 * (P - 1 - p) + 1], 0};
      wmem[(size_t)i * P + p] = (int8_t)strtol(byte, NULL, 16);
    }
  }
  fclose(fp);
  pmem = calloc(PRM_DEPTH, 8); read_hex64(dir, "params.mem", pmem, PRM_DEPTH);
  uint64_t *tmp = calloc(TAB_DEPTH > LUT_DEPTH ? TAB_DEPTH : LUT_DEPTH, 8);
  read_hex64(dir, "tables.mem", tmp, TAB_DEPTH);
  tab = calloc(TAB_DEPTH, 4);
  for (int i = 0; i < TAB_DEPTH; i++)           /* sign-extend from TAB_W bits */
    tab[i] = (int32_t)((int64_t)(tmp[i] << (64 - TAB_W)) >> (64 - TAB_W));
  read_hex64(dir, "luts.mem", tmp, LUT_DEPTH);
  lut = malloc(LUT_DEPTH);
  for (int i = 0; i < LUT_DEPTH; i++) lut[i] = (uint8_t)tmp[i];
  uint64_t e[256];
  read_hex64(dir, "exp.mem", e, 256);
  for (int i = 0; i < 256; i++) explut[i] = (uint16_t)e[i];
  free(tmp);

  buf = calloc((size_t)NBUF * VLEN, 1);
  R = calloc(C, 2); L = calloc(V, 2); S = calloc(C, 4); hist = calloc(T, sizeof(int)); HS16 = calloc(VLEN, 2);
  Kc = calloc((size_t)NL * T * KVD, 1); Vc = calloc((size_t)NL * T * KVD, 1);
}

static double now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s <memdir> [--gen N] [--reps N]\n", argv[0]); return 2; }
  const char *dir = argv[1];
  int gen = 0, reps = 3;
  const char *tvf = NULL;
  for (int i = 2; i < argc - 1; i++) {
    if (!strcmp(argv[i], "--gen")) gen = atoi(argv[i + 1]);
    if (!strcmp(argv[i], "--reps")) reps = atoi(argv[i + 1]);
    if (!strcmp(argv[i], "--tv")) tvf = argv[i + 1];
  }
  load(dir);

  if (gen) {                                          /* greedy generation from BOS */
    int tok = 1;
    printf("%d", tok);
    double t0 = now();
    for (int t = 0; t < gen && t < T; t++) {
      step(tok, t);
      int best = 0;
      for (int v = 1; v < V; v++) if (L[v] > L[best]) best = v;
      tok = best;
      printf(" %d", tok);
    }
    printf("\n");
    fprintf(stderr, "%.1f us/token\n", 1e6 * (now() - t0) / gen);
    return 0;
  }

  /* 1) bit-exact check against the golden vectors */
  FILE *fp = tvf ? fopen(tvf, "r") : open_in(dir, "tv.txt");
  if (!fp) die("cannot open", tvf);
  int nseq, nv;
  if (fscanf(fp, "%d %d", &nseq, &nv) != 2 || nv != V) die("bad tv.txt", NULL);
  int **seqs = calloc(nseq, sizeof *seqs), *lens = calloc(nseq, sizeof(int));
  long steps = 0, errors = 0;
  for (int s = 0; s < nseq; s++) {
    if (fscanf(fp, "%d", &lens[s]) != 1) die("bad tv.txt", NULL);
    seqs[s] = calloc(lens[s], sizeof(int));
    for (int t = 0; t < lens[s]; t++) {
      if (fscanf(fp, "%d", &seqs[s][t]) != 1) die("bad tv.txt", NULL);
      step(seqs[s][t], t);
      for (int v = 0; v < V; v++) {
        int g;
        if (fscanf(fp, "%d", &g) != 1) die("bad tv.txt", NULL);
        if (g != L[v]) { if (errors < 5) printf("MISMATCH seq %d t %d logit %d: c %d gold %d\n", s, t, v, L[v], g); errors++; }
      }
      steps++;
    }
  }
  fclose(fp);

  /* 2) timing: the same token sequences, `reps` times */
  double best = 1e30;
  for (int r = 0; r < reps; r++) {
    double t0 = now();
    for (int s = 0; s < nseq; s++)
      for (int t = 0; t < lens[s]; t++) step(seqs[s][t], t);
    double dt = now() - t0;
    if (dt < best) best = dt;
  }
  printf("RESULT %s steps %ld errors %ld us_per_token %.3f\n", dir, steps, errors, 1e6 * best / steps);
  printf(errors ? "FAIL\n" : "PASS: C simulator is bit-exact with the integer reference\n");
  return errors != 0;
}
