"""Bit-exact Python model of rtl/decision/dec_closed_top.sv (WP4.8, S7) and its ROM images.

    python3 cl_ref.py <model_name> [lm|rule|fsm] [n_scen] [steps]
        -> build/decision/cl/{params.mem, noise.mem, trace_<policy>.txt, exp_hash.mem, scenarios.json}
Scenarios: n_scen episodes spread evenly over the closed-loop dry-run set val_cl (closed_loop.cl_scenarios: five
fault classes x two noise levels, evaluation parameter ranges), never test_cl.  Directed edits on some of them
exercise the guard paths in the loop: invalid samples, FORCE_SAFE then RESUME, suppressed proposals.
Per step: FxPlant.actuate/observe -> tokens -> policy (integer LM/GRU program, rule or FSM) -> guard ->
trace word + FNV hash -> FxPlant.command/physics.  The engine stream is BOS, then V I T MODE ACT per step, positions
as in hw_ref.run_ref (an 80-step episode is 401 tokens: the ring-buffer KV path of the engine).
"""
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "zoo"))
from quant import IntRunner  # noqa: E402

from closed_loop import N_STEPS, cl_scenarios  # noqa: E402
from contract import ACT_BASE, BOS, MODE_BASE, NORMAL, ROOT  # noqa: E402
from guard import guard_step  # noqa: E402
from hw_ref import FNV0, FNVP, decide  # noqa: E402
from policies import FSMPolicy, rule_action  # noqa: E402
from sim_fx import FxPlant, rom_noise, rom_params  # noqa: E402
from tokenizer import bins_from_tokens, obs_tokens  # noqa: E402

OUT = os.environ.get("CL_REF_OUT", os.path.join(ROOT, "build", "decision", "cl"))


def directed(n, steps):
    """ground commands and suppressed proposals per scenario (n, steps); valid-flag edits are applied to the plant's
    noise table (the sensor dropouts live there)."""
    gc = np.zeros((n, steps), dtype=np.int64)
    sup = np.zeros((n, steps), dtype=np.int64)
    inval = []
    for j in range(n):
        kind = j % 6
        if kind == 1:
            inval.append((j, "vv", slice(10, 14)))            # persistent invalid voltage -> INVALID path
            inval.append((j, "iv", slice(30, 31)))
        elif kind == 2:
            gc[j, 12] = 2                                      # FORCE_SAFE, then RESUME
            gc[j, 20] = 1
        elif kind == 3:
            sup[j, 5] = 1                                      # suppressed proposals -> timeout fallback
            sup[j, 40:42] = 1
    return gc, sup, inval


def run_cl(fx, b, gc, sup, policy, q=None, steps=N_STEPS):
    """one episode b of FxPlant fx (B = 1 view): trace words and hash."""
    ir = IntRunner(q) if policy == "lm" else None
    fsm = FSMPolicy(1) if policy == "fsm" else None
    if ir is not None:
        ir.step(BOS, 0)
    pos, mode, inv, prev = 1, 0, 0, NORMAL
    words, h = [], FNV0
    fx.reset()
    for k in range(steps):
        fx.actuate()
        v, i, t, vv, iv, tv = (x[0] for x in fx.observe())
        v, i, t, vv, iv, tv = int(v), int(i), int(t), bool(vv), bool(iv), bool(tv)
        g, s = int(gc[k]), int(sup[k])
        tV, tI, tT = (int(x[0]) for x in obs_tokens(np.array([v]), np.array([i]), np.array([t]), np.array([vv]),
                                                    np.array([iv]), np.array([tv])))
        if policy == "lm":
            ir.step(tV, pos)
            ir.step(tI, pos + 1)
            ir.step(tT, pos + 2)
            prop = decide(ir.step(MODE_BASE + mode, pos + 3)[:4])
        elif policy == "rule":
            vb, ib, tb, anyinv = bins_from_tokens(np.array([tV]), np.array([tI]), np.array([tT]))
            prop = int(rule_action(vb, ib, tb, anyinv)[0])
        else:
            prop = int(fsm.act(np.array([tV]), np.array([tI]), np.array([tT]), np.array([mode]), np.array([prev]))[0])
        pv = s == 0
        a, m2, r, inv = (int(x) for x in guard_step(prop, pv, mode, v, i, t, vv, iv, tv, g, inv))
        if policy == "lm":
            ir.step(ACT_BASE + a, pos + 4)
            pos += 5
        w = (int(pv) << 11) | (m2 << 9) | (mode << 7) | (r << 4) | (a << 2) | prop
        words.append(w)
        h = ((h ^ w) * FNVP) & 0xFFFFFFFF
        fx.command(np.array([a]), np.array([m2]))
        fx.physics()
        prev, mode = a, m2
    return words, h


def build(n, steps, split="val_cl"):
    """the n scenarios (FxPlant views), directed edits, ROM images."""
    assert not split.startswith("test")
    P, bank, cls = cl_scenarios(split)
    B = len(cls)
    idx = [int(j * B // n) for j in range(n)]
    gc, sup, inval = directed(n, steps)
    plants = []
    for j, b in enumerate(idx):
        fx = FxPlant({k: np.asarray(v)[b:b + 1] for k, v in P.items()}, bank, src=[b])
        plants.append(fx)
    for j, key, sl in inval:                                   # invalid samples: in the plant's noise table
        plants[j].Z[key][0, sl] = False
    K = {k: np.concatenate([fx.K[k] for fx in plants]) for k in plants[0].K}
    Z = {k: np.concatenate([fx.Z[k] for fx in plants]) for k in plants[0].Z}
    return plants, idx, [cls[b] for b in idx], gc, sup, rom_params(K, range(n)), rom_noise(Z, range(n), steps, gc, sup)


def main():
    name = sys.argv[1]
    policy = sys.argv[2] if len(sys.argv) > 2 else "lm"
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    steps = int(sys.argv[4]) if len(sys.argv) > 4 else N_STEPS
    os.makedirs(OUT, exist_ok=True)
    plants, idx, cls, gc, sup, prm, noi = build(n, steps)
    with open(os.path.join(OUT, "params.mem"), "w") as f:
        f.write("".join(f"{w:016x}\n" for w in prm))
    with open(os.path.join(OUT, "noise.mem"), "w") as f:
        f.write("".join(f"{w:016x}\n" for w in noi))
    q = pickle.load(open(os.path.join(ROOT, "build", "decision", f"{name}.qprog.pkl"), "rb")) if policy == "lm" else None
    rows = []
    for j, fx in enumerate(plants):
        words, h = run_cl(fx, j, gc[j], sup[j], policy, q, steps)
        rows.append(dict(base=j, n=steps, words=words, hash=h))
    with open(os.path.join(OUT, "exp_hash.mem"), "w") as f:
        f.write("".join(f"{r['hash']:08x}\n" for r in rows))
    with open(os.path.join(OUT, f"trace_{policy}.txt"), "w") as f:
        f.write(f"{len(rows)}\n")
        for r in rows:
            f.write(f"{r['base']} {r['n']} {r['hash']} " + " ".join(str(w) for w in r["words"]) + "\n")
    acts = np.array([[(w >> 2) & 3 for w in r["words"]] for r in rows])
    summ = dict(policy=policy, model=name if policy == "lm" else None, scenarios=len(rows), steps=int(acts.size),
                tokens_per_scenario=1 + 5 * steps, applied_hist=np.bincount(acts.ravel(), minlength=4).tolist())
    json.dump(dict(split="val_cl", episodes=idx, classes=cls, steps=steps, summary=summ),
              open(os.path.join(OUT, "scenarios.json"), "w"))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
