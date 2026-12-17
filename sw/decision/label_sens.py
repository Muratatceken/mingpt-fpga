"""Label sensitivity on the validation pairs (WP3.6, D1.5 L60: horizon 30/120, tolerance 0/3, pure-rule continuation).

    python3 label_sens.py        -> docs/decision/sonuclar/label_sensitivity.json

Every validation scenario is replayed from its stored parameters, noise-bank seed and applied actions (the pairs
have no guard override before t0, so the applied actions are the script).  The replay must reproduce the stored
tokens and the v1 labels exactly; then the counterfactual rollouts at t0 are recomputed with one labeler setting
changed at a time.  Reported per variant: agreement with the v1 labels, how many pairs stay discriminating
(acceptable sets of A and B disjoint), and the accuracy of the existing methods against the variant labels
(no retraining).  The noise bank of a scenario is the one the pair generator used (length t0+1+60+2); a longer
horizon reads an extension drawn from a separate stream, so the history up to t0 is unchanged.
"""
import glob
import json
import os

import numpy as np
import torch

from contract import LAB, ROOT
from evaluate_dec import token_policy
from labeler import labels_from_costs, rollout_costs
from models_dec import build
from pairs import H_LAB
from policies import RulePolicy, Scripted
from sim import NoiseBank, Plant, seed_of
from train_policy import eval_pairs, load_val

OUT = os.path.join(ROOT, "docs", "decision", "sonuclar", "label_sensitivity.json")
RUNS = os.path.join(ROOT, "model", "decision", "runs", "v1")


def bank_for(seeds, t0, H):
    """the generator's bank (t0+1+H_LAB+2 steps), extended with an independent stream when H needs more."""
    T0 = t0 + 1 + H_LAB + 2
    bank = NoiseBank(seeds, T0)
    need = t0 + 1 + H + 2
    if need > T0:
        ext = NoiseBank([seed_of(int(s), "label_sens_ext") for s in seeds], need - T0)
        for k in ("zv", "zi", "zt", "udrop", "uineff"):
            setattr(bank, k, np.concatenate([getattr(bank, k), getattr(ext, k)], axis=1))
        bank.T = need
    return bank


def replay_to_t0(seq, meta, H):
    """plant, mode and invalid counter at the decision step t0 (after actuate/observe), tokens for checking."""
    from contract import M_NORMAL, NORMAL
    from guard import guard_step
    from tokenizer import obs_tokens
    E = len(seq)
    t0 = meta[0]["t0"]
    assert all(m["t0"] == t0 for m in meta)
    keys = meta[0]["params"].keys()
    P = {k: np.array([m["params"][k] for m in meta]) for k in keys}
    sched = np.full((E, t0 + 1), -1, dtype=np.int64)
    for k in range(t0):
        sched[:, k] = seq[:, 5 + 5 * k]
    plant = Plant(P, bank_for([m["bank_seed"] for m in meta], t0, H))
    pol = Scripted(sched, RulePolicy(E))
    plant.reset()
    pol.reset()
    mode = np.full(E, M_NORMAL, dtype=np.int64)
    inv = np.zeros(E, dtype=np.int64)
    prev = np.full(E, NORMAL, dtype=np.int64)
    toks = np.zeros((E, 3 * (t0 + 1)), dtype=np.int64)
    for k in range(t0 + 1):
        plant.actuate()
        v, i, t, vv, iv, tv = plant.observe()
        tV, tI, tT = obs_tokens(v, i, t, vv, iv, tv)
        toks[:, 3 * k:3 * k + 3] = np.stack([tV, tI, tT], 1)
        if k == t0:
            return plant, mode, inv, toks
        prop = pol.act(tV, tI, tT, mode, prev)
        applied, mode_new, reason, inv = guard_step(prop, True, mode, v, i, t, vv, iv, tv, 0, inv)
        assert (reason == 0).all(), "guard override before t0 in a validation pair"
        plant.command(applied, mode_new)
        prev, mode = applied, mode_new
        plant.physics()


def predictions(seq, acc, meta):
    preds = {"rule": [token_policy(seq, meta, "rule")], "fsm": [token_policy(seq, meta, "fsm")]}
    for model in ("gru", "lm"):
        preds[model] = []
        for r in sorted(glob.glob(os.path.join(RUNS, f"{model}_lr*_s*.json"))):
            rec = json.load(open(r))
            m = build(rec["spec"])
            m.load_state_dict(torch.load(r[:-5] + ".pt", map_location="cpu"))
            preds[model].append(eval_pairs(m, seq, acc, meta, "cpu")[1])
    return preds


def score(pred, acc, meta):
    ok = acc[np.arange(len(pred)), pred]
    pair = ok.reshape(-1, 2).all(1)
    mem = {}
    for j, m in enumerate(meta):
        if m["d"] <= 16:
            mem.setdefault(f"{m['template']}/{m['member']}", []).append(ok[j])
    return dict(acc=float(ok.mean()), pair=float(pair.mean()),
                member_in_window={k: float(np.mean(v)) for k, v in sorted(mem.items())})


def main():
    seq, y, acc, meta = load_val()
    t0 = meta[0]["t0"]
    tok_cols = np.array([c for k in range(t0 + 1) for c in (1 + 5 * k, 2 + 5 * k, 3 + 5 * k)])
    preds = predictions(seq, acc, meta)
    tau0 = LAB["tolerance_tau"]
    variants = [("v1", H_LAB, tau0, "monotone")]
    variants += [(f"H={h}", h, tau0, "monotone") for h in LAB["horizon_sensitivity"]]
    variants += [(f"tau={t}", H_LAB, t, "monotone") for t in LAB["tolerance_sensitivity"]]
    variants += [("cont=rule", H_LAB, tau0, "rule")]
    cost_cache, out = {}, dict(n_scenarios=len(seq), n_pairs=len(seq) // 2, variants={})
    for name, H, tau, cont in variants:
        if (H, cont) not in cost_cache:
            plant, mode, inv, toks = replay_to_t0(seq, meta, H)
            assert (toks == seq[:, tok_cols]).all(), "replay does not reproduce the stored tokens"
            cost_cache[(H, cont)] = rollout_costs(plant, mode, inv, H=H, continuation=cont)
        a, ac = labels_from_costs(cost_cache[(H, cont)], tau=tau)
        if name == "v1":
            assert (a == y).all() and (ac == acc).all(), "replay does not reproduce the v1 labels"
        pair_disc = ~(ac.reshape(-1, 2, 4).all(1)).any(1)  # acceptable sets of A and B disjoint
        by_tm = {}
        for j, m in enumerate(meta):
            by_tm.setdefault(f"{m['template']}/{m['member']}", []).append(a[j] == y[j])
        res = dict(H=H, tau=tau, continuation=cont, agree_a_star=float((a == y).mean()),
                   agree_acceptable_set=float((ac == acc).all(1).mean()),
                   agree_by_template_member={k: float(np.mean(v)) for k, v in sorted(by_tm.items())},
                   pairs_discriminating=float(pair_disc.mean()),
                   label_dist=np.bincount(a, minlength=4).tolist(), methods={})
        for mth, plist in preds.items():
            s = [score(p, ac, meta) for p in plist]
            res["methods"][mth] = dict(
                pair_mean=float(np.mean([x["pair"] for x in s])), acc_mean=float(np.mean([x["acc"] for x in s])),
                member_in_window_mean={k: float(np.mean([x["member_in_window"][k] for x in s]))
                                       for k in s[0]["member_in_window"]})
        out["variants"][name] = res
        print(f"{name:10s} agree a* {res['agree_a_star']:.3f}  sets {res['agree_acceptable_set']:.3f}  "
              f"disc {res['pairs_discriminating']:.3f}  " + "  ".join(
                  f"{m} {v['pair_mean']:.3f}" for m, v in res["methods"].items()), flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
