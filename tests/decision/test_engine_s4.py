"""S4 engine semantics: 16-bit GRU state (hand-computed) and the ring-buffer equivalence of banded attention."""
import os
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "sw", "zoo"))

from quant import IntRunner, enable_hs16  # noqa: E402


def gru_prog(h0, z, hb):
    """HRESET h0; A <- z; B <- hb (table rows by token); GRUUPD; logits <- 0."""
    tab = dict(h0=np.array(h0), zt=np.array([z]), ht=np.array([hb]), lg=np.zeros((1, 4), dtype=np.int64))
    ops = [dict(op="HRESET", table="h0"), dict(op="EMB8", table="zt", dst="A"), dict(op="EMB8", table="ht", dst="B"),
           dict(op="GRUUPD", z="A", hb="B"), dict(op="TABLOGIT", table="lg")]
    return SimpleNamespace(ops=ops, tab=tab)


def test_hs16_update_by_hand():
    # h = -2/128, z = 64/128, h~ = -108/128:  h16 = -512 + ((64 * (-27648 + 512) + 64) >> 7) = -512 - 13568 = -14080
    # INT8 view (-14080 + 128) >> 8 = -55 (floor of -54.5); the 8-bit update gives -2 + ((64 * -106 + 64) >> 7) = -55
    q = enable_hs16(gru_prog([-2, 100], [64, 3], [-108, 127]))
    r = IntRunner(q)
    r.step(0, 0)
    assert r.HS16.tolist() == [-14080, 100 * 256 + ((3 * (127 * 256 - 25600) + 64) >> 7)]
    assert r.HS.tolist()[0] == -55
    # second token: the state is not reset (HRESET only at t = 0); small z keeps the fraction the 8-bit state loses
    r.step(0, 1)
    h16 = -14080 + ((64 * (-108 * 256 + 14080) + 64) >> 7)
    assert r.HS16[0] == h16 and r.HS[0] == (h16 + 128) >> 8


def test_hs16_small_gate_is_not_lost():
    # z = 1/128 and a gap of 3/128: the 8-bit update rounds the step away ((1*3 + 64) >> 7 = 0), the 16-bit one keeps it
    q8, q16 = gru_prog([0], [1], [3]), enable_hs16(gru_prog([0], [1], [3]))
    r8, r16 = IntRunner(q8), IntRunner(q16)
    for t in range(200):
        r8.step(0, t)
        r16.step(0, t)
    assert r8.HS[0] == 0
    assert r16.HS[0] >= 2                            # 200 steps of 3/128 * 1/128 * (1 - ...) accumulate


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "build", "decision", "lm_s0.qprog.pkl")),
                    reason="needs the lm_s0 INT8 export")
def test_banded_lm_depends_only_on_the_window():
    """past the receptive field (2 layers x 64 = 127 tokens) the logits do not depend on older tokens, so a
    stream position t gives the same logits as the same last 127 tokens replayed from a shifted start."""
    q = pickle.load(open(os.path.join(ROOT, "build", "decision", "lm_s0.qprog.pkl"), "rb"))
    rng = np.random.default_rng(0)
    toks = rng.integers(0, 40, 600).tolist()
    a = IntRunner(q)
    la = [a.step(tk, t) for t, tk in enumerate(toks)]
    # same tokens from position 300 - 140 on, at absolute positions shifted by a multiple of the RoPE period
    b = IntRunner(q)
    start = 300 - 140
    for j, tk in enumerate(toks[start:400]):
        lb = b.step(tk, start + 256 * 2 + j) if j else (b.step(tk, 0), b.step(tk, start + 256 * 2))[1]
        t = start + j
        if t >= start + 127:
            assert np.array_equal(lb, la[t]), t
