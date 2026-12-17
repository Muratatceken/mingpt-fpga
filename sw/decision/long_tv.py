"""Golden vectors for token streams longer than the engine context (S4: ring-buffer KV, 16-bit GRU state).

The stream is the decision token stream of several validation scenarios laid end to end after one BOS:
BOS, then each scenario's steps (V I T MODE ACT) up to and including its decision step. Positions are absolute;
the engine sees pos = t mod T and wrap = (t >= T) (tb/tb_zoo.sv, rtl/decision/decision_top.sv). Every logit of
every step comes from quant.IntRunner, the integer specification.

    python3 long_tv.py lm_s0 --tokens 1000         -> build/decision/long/lm_s0_tv.txt
    TV=build/decision/long/lm_s0_tv.txt scripts/zoo_sim.sh mem/decision/lm_s0 1 spec
    zoo_run mem/decision/lm_s0 --tv build/decision/long/lm_s0_tv.txt
Validation scenarios only (never the test split).
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "zoo"))
from quant import IntRunner  # noqa: E402

from contract import BOS, ROOT  # noqa: E402
from train_policy import load_val  # noqa: E402

OUT = os.path.join(ROOT, "build", "decision", "long")


def stream(n_tokens, first=0):
    """BOS + whole decision steps of consecutive validation scenarios until n_tokens."""
    seq, _, _, meta = load_val()
    toks, j = [BOS], first
    while len(toks) < n_tokens:
        end = 4 + 5 * meta[j]["t0"] + 1                   # through the decision step's MODE token
        steps = [int(v) for v in seq[j, 1:end + 1]]        # BOS dropped; ACT of the decision step kept
        toks += steps[:n_tokens - len(toks)]
        j += 2
    return toks


def golden(q, toks):
    ir = IntRunner(q)
    return [np.asarray(ir.step(tk, t)).astype(np.int64) for t, tk in enumerate(toks)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--tokens", type=int, default=1000)
    ap.add_argument("--first", type=int, default=0, help="first validation scenario")
    a = ap.parse_args()
    q = pickle.load(open(os.path.join(ROOT, "build", "decision", f"{a.name}.qprog.pkl"), "rb"))
    toks = stream(a.tokens, a.first)
    lg = golden(q, toks)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{a.name}_tv.txt")
    with open(path, "w") as f:
        f.write(f"1 {len(lg[0])}\n{len(toks)}\n")
        for tk, l in zip(toks, lg):
            f.write(f"{tk} " + " ".join(str(int(x)) for x in l) + "\n")
    print(json.dumps(dict(name=a.name, tokens=len(toks), out=os.path.relpath(path, ROOT))))


if __name__ == "__main__":
    main()
