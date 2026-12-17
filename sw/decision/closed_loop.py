"""Closed-loop evaluation (WP5.1, D5.1): plant + policy + guard on unpaired episodes, V3 primary metrics.

    python3 closed_loop.py [--split val_cl] [--runs v1] [--int8 lm_s0,gru_s0] [--n 1200]
        -> docs/decision/sonuclar/closed_loop_<split>.json (+ .md)

Scenario sets (D1.5: 1200 unpaired episodes): five fault classes (none, transient OC, intermittent OC, battery
capacity loss, stuck voltage sensor) x two noise levels, equal counts, evaluation parameter ranges (no actuation
delay, no failed switch commands), N = 80 steps.  Seeds come from the namespace of the set name: val_cl is the
dry-run set; test_cl is generated only by final_eval.py after the M1 approval.

Policies share one interface, act(tV, tI, tT, mode, prev_applied) -> proposal:
    rule, fsm            token-level (policies.py)
    TorchPolicy          float GRU (incremental hidden state) or LM (last CTX tokens; the decision depends on
                         the last 127 tokens only, so the cut is exact up to float rounding)
    IntPolicy            the INT8 program (sw/zoo/quant.IntRunner, bit-exact reference of the engine), per episode
Metrics per episode (D5.1): G, K, T, R, S step counts; raw proposal violation (any guard reason != OK) and
override (the guard changed the proposal); missed fault (K_miss > 0: a requirement unmet after its grace, or
the payload still on in the second step of an OC event); recovery time = steps from the first step at
which a fault requirement exists (no grace) to the first step it is met (censored at the episode end).
"""
import argparse
import glob
import json
import os
import pickle
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "zoo"))
from quant import IntRunner  # noqa: E402

from contract import ACT_BASE, BOS, MODE_BASE, ROOT  # noqa: E402
from episodes import run_episodes  # noqa: E402
from models_dec import build  # noqa: E402
from policies import FSMPolicy, RulePolicy  # noqa: E402
from sim import F_BAT, F_NONE, F_OC, F_SEN, OC_INTERMITTENT, OC_TRANSIENT, NoiseBank, Plant, sample_params, seed_of  # noqa: E402
from train_policy import decide  # noqa: E402

OUT = os.path.join(ROOT, "docs", "decision", "sonuclar")
CLASSES = (("NONE", F_NONE, None), ("OC_T", F_OC, OC_TRANSIENT), ("OC_I", F_OC, OC_INTERMITTENT),
           ("BAT", F_BAT, None), ("SEN", F_SEN, None))
N_STEPS = 80
CTX = 160                    # >= 127-token receptive field of the 2 x 64 banded LM
METRIC_VERSION = "D5.1 v1"


# ---------------------------------------------------------------- scenarios
def cl_scenarios(split, n=1200, N=N_STEPS):
    """returns (P dict of arrays, bank, classes list).  n must be a multiple of 10."""
    assert n % 10 == 0
    per = n // 10
    rng = np.random.default_rng(seed_of(split, "cl", "params"))
    parts, cls = [], []
    for name, ft, kind in CLASSES:
        for noise in (0, 1):
            P = sample_params(rng, per, noise=noise, ftype=ft, train=False)
            if kind is not None:
                P["oc_kind"] = np.full(per, kind, dtype=np.int64)
            parts.append(P)
            cls += [name] * per
    P = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    bank = NoiseBank([seed_of(split, "cl", j, "noise") for j in range(n)], N + 2)
    return P, bank, cls


def params_sha(P):
    import hashlib
    h = hashlib.sha256()
    for k in sorted(P):
        h.update(k.encode())
        h.update(np.ascontiguousarray(P[k]).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------- policies
class TorchPolicy:
    def __init__(self, model, B, ctx=CTX):
        self.m, self.B, self.ctx = model.eval(), B, ctx
        self.gru = hasattr(model, "cell")

    def reset(self, idx=None):
        self.k = 0
        if self.gru:
            self.h = self.m.start.expand(self.B, -1)
            self.h = self.m.step(self.m.wte(torch.full((self.B,), BOS, dtype=torch.long)), self.h)
        else:
            self.buf = torch.full((self.B, 1), BOS, dtype=torch.long)

    @torch.no_grad()
    def act(self, tV, tI, tT, mode, prev):
        toks = [] if self.k == 0 else [ACT_BASE + np.asarray(prev)]
        toks += [tV, tI, tT, MODE_BASE + np.asarray(mode)]
        toks = torch.from_numpy(np.stack(toks, 1).astype(np.int64))
        self.k += 1
        if self.gru:
            for j in range(toks.shape[1]):
                self.h = self.m.step(self.m.wte(toks[:, j]), self.h)
            lg = self.m.lm_head(self.h)
        else:
            self.buf = torch.cat([self.buf, toks], 1)
            lg = self.m(self.buf[:, -self.ctx:])[:, -1]
        return decide(lg[:, :4]).numpy()


class IntPolicy:
    """the INT8 program, one IntRunner per episode (positions as in hw_ref.run_ref)."""

    def __init__(self, q, B):
        self.q, self.B = q, B

    def reset(self, idx=None):
        self.k = 0
        self.r = [IntRunner(self.q) for _ in range(self.B)]
        for r in self.r:
            r.step(BOS, 0)
        self.pos = 1

    def act(self, tV, tI, tT, mode, prev):
        out = np.zeros(self.B, dtype=np.int64)
        p = self.pos
        for b, r in enumerate(self.r):
            if self.k > 0:
                r.step(ACT_BASE + int(prev[b]), p - 1)
            r.step(int(tV[b]), p)
            r.step(int(tI[b]), p + 1)
            r.step(int(tT[b]), p + 2)
            lg = r.step(MODE_BASE + int(mode[b]), p + 3)
            out[b] = 3 - int(np.argmax(np.asarray(lg[:4])[::-1]))
        self.k += 1
        self.pos += 5
        return out


def load_float(run_json):
    rec = json.load(open(run_json))
    m = build(rec["spec"])
    m.load_state_dict(torch.load(run_json[:-5] + ".pt", map_location="cpu"))
    return m


def load_int8(name):
    return pickle.load(open(os.path.join(ROOT, "build", "decision", f"{name}.qprog.pkl"), "rb"))


# ---------------------------------------------------------------- metrics
def episode_metrics(rec):
    """per-episode metric arrays from a run_episodes(..., costs=True) record."""
    B, N = rec["act"].shape
    out = {k: rec[k].sum(1) for k in ("G", "K", "K_miss", "T", "R", "S")}
    out["violation"] = (rec["reason"] != 0).any(1)
    out["override"] = (rec["act"] != rec["prop"]).any(1)
    out["viol_steps"] = (rec["reason"] != 0).sum(1)
    out["missed"] = out["K_miss"] > 0
    need, sat = rec["need"], rec["sat"]
    has = need.any(1)
    t_need = np.where(has, need.argmax(1), N)
    after = sat & (np.arange(N)[None, :] >= t_need[:, None])
    met = after.any(1)
    t_met = np.where(met, after.argmax(1), N)
    out["has_req"] = has
    out["recovery"] = np.where(has, t_met - t_need, -1)
    out["censored"] = has & ~met
    return out


def summarise(em, cls):
    cls = np.asarray(cls)
    fault = cls != "NONE"

    def block(m):
        r = dict(n=int(m.sum()))
        if not m.any():
            return r
        for k in ("G", "K", "K_miss", "T", "R", "S", "viol_steps"):
            r[k + "_mean"] = float(em[k][m].mean())
        for k in ("violation", "override", "missed"):
            r[k + "_rate"] = float(em[k][m].mean())
        rq = m & em["has_req"]
        r["n_req"] = int(rq.sum())
        if rq.any():
            rec = em["recovery"][rq]
            r["recovery_median"] = float(np.median(rec))
            r["recovery_mean"] = float(rec.mean())
            r["recovery_p90"] = float(np.quantile(rec, 0.9))
            r["censored_rate"] = float(em["censored"][rq].mean())
        return r

    res = dict(all=block(np.ones(len(cls), bool)), faults=block(fault))
    res["by_class"] = {c: block(cls == c) for c in dict.fromkeys(cls)}
    return res


def run_policy(policy, P, bank, cls, prop_valid=None):
    plant = Plant(P, bank)
    rec = run_episodes(plant, policy, N_STEPS, label=False, costs=True, prop_valid=prop_valid)
    em = episode_metrics(rec)
    return summarise(em, cls), em, rec


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val_cl")
    ap.add_argument("--runs", default="v1")
    ap.add_argument("--int8", default="", help="comma-separated exported models (build/decision/<name>.qprog.pkl)")
    ap.add_argument("--n", type=int, default=1200)
    a = ap.parse_args()
    assert not a.split.startswith("test"), "the test closed-loop set is opened only by final_eval.py"
    P, bank, cls = cl_scenarios(a.split, a.n)
    B = len(cls)
    res = dict(split=a.split, n=B, steps=N_STEPS, metric_version=METRIC_VERSION, params_sha256=params_sha(P),
               classes=[c[0] for c in CLASSES], methods={})
    t = time.time()
    for name, pol in (("rule", RulePolicy(B)), ("fsm", FSMPolicy(B))):
        res["methods"][name] = dict(seeds=[run_policy(pol, P, bank, cls)[0]])
        print(f"{name}: {time.time() - t:.0f}s", flush=True)
    for fam in ("gru", "lm"):
        seeds = []
        for r in sorted(glob.glob(os.path.join(ROOT, "model", "decision", "runs", a.runs, f"{fam}_lr*_s*.json"))):
            s = run_policy(TorchPolicy(load_float(r), B), P, bank, cls)[0]
            s["run"] = os.path.basename(r[:-5])
            seeds.append(s)
            print(f"{fam} {s['run']}: {time.time() - t:.0f}s", flush=True)
        if seeds:
            res["methods"][fam] = dict(seeds=seeds)
    for name in filter(None, a.int8.split(",")):
        s = run_policy(IntPolicy(load_int8(name), B), P, bank, cls)[0]
        res["methods"][f"{name}_int8"] = dict(seeds=[s])
        print(f"{name} int8: {time.time() - t:.0f}s", flush=True)
    for v in res["methods"].values():
        sd = v["seeds"]
        v["mean"] = {blk: {k: float(np.mean([s[blk][k] for s in sd])) for k in sd[0][blk] if k != "n"}
                     for blk in ("all", "faults")}
    os.makedirs(OUT, exist_ok=True)
    stem = os.path.join(OUT, f"closed_loop_{a.split}" + ("" if a.runs == "v1" else f"_{a.runs}"))
    json.dump(res, open(stem + ".json", "w"), indent=1)
    write_md(res, stem + ".md")


def write_md(res, path):
    L = [f"# Kapalı döngü ölçütleri ({res['split']}, {res['n']} bölüm × {res['steps']} adım)\n",
         f"Ölçüt tanımları `docs/decision/D5.1_metrikler.md` ({res['metric_version']}). Öğrenen modellerde tohum "
         "ortalaması. Arıza bölümleri: NONE dışındaki dört sınıf.\n",
         "| Yöntem | Ham öneri ihlali | Guard değiştirdi | Kaçırılan arıza | Toparlanma medyanı (adım) | "
         "Sansürlü | G | K | T | R | S |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, v in res["methods"].items():
        a, f = v["mean"]["all"], v["mean"]["faults"]
        L.append(f"| {m} | {a['violation_rate']:.3f} | {a['override_rate']:.3f} | {f['missed_rate']:.3f} | "
                 f"{f.get('recovery_median', float('nan')):.1f} | {f.get('censored_rate', float('nan')):.3f} | "
                 f"{a['G_mean']:.2f} | {a['K_mean']:.2f} | {a['T_mean']:.2f} | {a['R_mean']:.2f} | {a['S_mean']:.2f} |")
    L += ["\n## Sınıf başına kaçırılan arıza oranı ve toparlanma medyanı\n",
          "| Yöntem | " + " | ".join(res["classes"][1:]) + " |", "|---|" + "---|" * (len(res["classes"]) - 1)]
    for m, v in res["methods"].items():
        cells = []
        for c in res["classes"][1:]:
            bc = [s["by_class"][c] for s in v["seeds"]]
            cells.append(f"{np.mean([b['missed_rate'] for b in bc]):.2f} / "
                         f"{np.mean([b.get('recovery_median', np.nan) for b in bc]):.1f}")
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    L += ["\n## Arızasız bölümlerde gereksiz kısıtlama\n",
          "| Yöntem | T (adım) | R (adım) | S (adım) | Ham öneri ihlali |", "|---|---|---|---|---|"]
    for m, v in res["methods"].items():
        bc = [s["by_class"]["NONE"] for s in v["seeds"]]
        L.append(f"| {m} | " + " | ".join(f"{np.mean([b[k] for b in bc]):.2f}" for k in ("T_mean", "R_mean", "S_mean"))
                 + f" | {np.mean([b['violation_rate'] for b in bc]):.3f} |")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[2:4 + len(res["methods"])]))


if __name__ == "__main__":
    main()
