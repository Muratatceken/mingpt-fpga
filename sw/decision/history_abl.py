"""History ablation at inference time (WP3.6): how much of the past does each method use?

    python3 history_abl.py [--runs v1]      -> docs/decision/sonuclar/history_ablation.json

The input at the decision step t0 is cut to the last k steps (BOS + steps t0-k+1 .. t0, i.e. the recurrent state
or the attention context starts fresh k steps back); k = t0+1 is the full history.  No retraining.  For a pair whose
members share their last d steps, any k < d gives both members the same input, so the pair accuracy of such
cells is 0 by construction (the lemma of the progress review); the informative part is d <= k.  The FSM is
truncated the same way (fresh state k steps back).
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

from contract import BOS, NORMAL, ROOT
from models_dec import build
from policies import FSMPolicy
from train_policy import decide, load_val

OUT = os.path.join(ROOT, "docs", "decision", "sonuclar", "history_ablation.json")
KS = (1, 2, 4, 8, 16, 32, 48)


def cut(seq, t0, k):
    k = min(k, t0 + 1)
    s0 = t0 - k + 1
    body = seq[:, 1 + 5 * s0:4 + 5 * t0 + 1]
    return np.concatenate([np.full((len(seq), 1), BOS, dtype=seq.dtype), body], axis=1)


def fsm_cut(seq, t0, k):
    k = min(k, t0 + 1)
    E = len(seq)
    fsm = FSMPolicy(E)
    prev = np.full(E, NORMAL, dtype=np.int64)
    for s in range(t0 - k + 1, t0 + 1):
        a = fsm.act(seq[:, 1 + 5 * s], seq[:, 2 + 5 * s], seq[:, 3 + 5 * s], 0, prev)
        prev = seq[:, 5 + 5 * s]
    return a


@torch.no_grad()
def model_cut(m, seq, t0, k):
    x = torch.from_numpy(cut(seq, t0, k)).long()
    return decide(m(x)[:, -1, :4]).numpy()


def score(pred, acc, meta):
    ok = acc[np.arange(len(pred)), pred]
    pair = ok.reshape(-1, 2).all(1)
    by = {}
    for j, m in enumerate(meta[::2]):
        by.setdefault(f"d{m['d']}", []).append(pair[j])
        by.setdefault(f"{m['template']}/d{m['d']}", []).append(pair[j])
    return dict(pair=float(pair.mean()), acc=float(ok.mean()), by={k: float(np.mean(v)) for k, v in sorted(by.items())})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="v1")
    a = ap.parse_args()
    seq, y, acc, meta = load_val()
    t0 = meta[0]["t0"]
    res = dict(ks=list(KS), t0=t0, methods={})
    res["methods"]["fsm"] = {str(k): [score(fsm_cut(seq, t0, k), acc, meta)] for k in KS}
    for fam in ("gru", "lm"):
        runs = sorted(glob.glob(os.path.join(ROOT, "model", "decision", "runs", a.runs, f"{fam}_lr*_s*.json")))
        per_k = {str(k): [] for k in KS}
        for r in runs:
            rec = json.load(open(r))
            m = build(rec["spec"]).eval()
            m.load_state_dict(torch.load(r[:-5] + ".pt", map_location="cpu"))
            for k in KS:
                per_k[str(k)].append(score(model_cut(m, seq, t0, k), acc, meta))
        res["methods"][fam] = per_k
    for mth, per_k in res["methods"].items():
        print(mth, "  ".join(f"k={k}: {np.mean([s['pair'] for s in v]):.3f}" for k, v in per_k.items()))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
