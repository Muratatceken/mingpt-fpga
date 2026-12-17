"""Fixed-point plant (sim_fx.FxPlant, the FPGA plant) against the float plant (sim.Plant), on val_cl (S7).

    python3 fx_compare.py [--int8 gru_s0,lm_s0] [--n 1200]
        -> docs/decision/sonuclar/sim_fx.json (+ .md)
(1) replay: the float closed loop of the FSM is recorded and its applied actions and modes are replayed on both
    plants; per channel the share of identical sensor codes and the largest difference, plus the true-voltage gap.
(2) closed loop: each policy runs on both plants; the share of episodes with an identical applied-action sequence
    and the D5.1 metrics side by side.  The comparisons of the study (H1-H3) use the float plant; the fixed-point
    plant is what the board's closed-loop demonstration runs.
"""
import argparse
import json
import os
import time

import numpy as np

from closed_loop import (N_STEPS, METRIC_VERSION, IntPolicy, cl_scenarios, episode_metrics, load_int8,
                         params_sha, summarise)
from contract import ROOT
from episodes import run_episodes
from policies import FSMPolicy, RulePolicy
from sim import Plant
from sim_fx import QS, FxPlant

OUT = os.path.join(ROOT, "docs", "decision", "sonuclar")


def replay(P, bank, cls):
    B = len(cls)
    rec = run_episodes(Plant(P, bank), FSMPolicy(B), N_STEPS, label=False)
    fx, fl = FxPlant(P, bank), Plant(P, bank)
    fx.reset(), fl.reset()
    d = {c: np.zeros((B, N_STEPS), dtype=np.int64) for c in "vit"}
    dv = np.zeros((B, N_STEPS))
    for k in range(N_STEPS):
        fx.actuate(), fl.actuate()
        v, i, t, *_ = fx.observe()
        dv[:, k] = fx.hidden()["v_true"] - fl.v_true()
        fl.observe()
        for c, a in (("v", v), ("i", i), ("t", t)):
            d[c][:, k] = a - rec[c][:, k]
        mn = rec["mode"][:, k + 1] if k + 1 < N_STEPS else rec["mode"][:, k]
        fx.command(rec["act"][:, k], mn), fl.command(rec["act"][:, k], mn)
        fx.physics(), fl.physics()
    out = {c: dict(identical=float((d[c] == 0).mean()), max_abs=int(np.abs(d[c]).max()),
                   n=int(d[c].size)) for c in "vit"}
    out["v_true_max_abs_uV"] = float(np.abs(dv).max() * 1e6)
    out["v_true_mean_abs_uV"] = float(np.abs(dv).mean() * 1e6)
    return out


def closed(policy_fn, P, bank, cls):
    res = {}
    acts = {}
    for name, plant in (("float", Plant(P, bank)), ("fixed", FxPlant(P, bank))):
        rec = run_episodes(plant, policy_fn(), N_STEPS, label=False, costs=True)
        res[name] = summarise(episode_metrics(rec), cls)
        acts[name] = rec["act"]
    same = (acts["float"] == acts["fixed"]).all(1)
    res["identical_episodes"] = float(same.mean())
    res["identical_steps"] = float((acts["float"] == acts["fixed"]).mean())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--int8", default="")
    ap.add_argument("--n", type=int, default=1200)
    a = ap.parse_args()
    P, bank, cls = cl_scenarios("val_cl", a.n)
    B = len(cls)
    t0 = time.time()
    res = dict(split="val_cl", n=B, steps=N_STEPS, metric_version=METRIC_VERSION, params_sha256=params_sha(P),
               fraction_bits=QS, replay=replay(P, bank, cls), closed_loop={})
    print(f"replay {time.time() - t0:.0f}s", flush=True)
    pols = [("rule", lambda: RulePolicy(B)), ("fsm", lambda: FSMPolicy(B))]
    for name in filter(None, a.int8.split(",")):
        q = load_int8(name)
        pols.append((f"{name}_int8", lambda q=q: IntPolicy(q, B)))
    for name, fn in pols:
        res["closed_loop"][name] = closed(fn, P, bank, cls)
        print(f"{name} {time.time() - t0:.0f}s", flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "sim_fx.json"), "w"), indent=1)
    write_md(res)


def write_md(r):
    rp = r["replay"]
    L = [f"# Sabit noktalı tesis ile float tesis ({r['split']}, {r['n']} bölüm × {r['steps']} adım)", "",
         "*Üreten: `sw/decision/fx_compare.py`. Kartta kapalı döngüyü koşan tesis `sim_fx.FxPlant` "
         "(`rtl/decision/dec_plant.sv` ile bit düzeyinde aynı); çalışmanın karşılaştırmaları (H1–H3) float tesiste.*", "",
         "**(1) Aynı eylemlerle sensör kodları.** FSM'in float kapalı döngüsündeki eylemler iki tesise de uygulandı:", "",
         "| Kanal | Aynı kod oranı | En büyük fark (kod) |", "|---|---|---|"]
    for c, lab in (("v", "Gerilim (mV)"), ("i", "Akım (mA)"), ("t", "Sıcaklık (0,1 °C)")):
        L.append(f"| {lab} | {rp[c]['identical']:.5f} | {rp[c]['max_abs']} |")
    L += ["", f"Gerçek gerilimde en büyük fark {rp['v_true_max_abs_uV']:.2f} µV (ortalama {rp['v_true_mean_abs_uV']:.2f} µV); "
          f"kod farkları yuvarlama sınırındaki örneklerden gelir.", "",
          "**(2) Kapalı döngü.** Her politika iki tesiste ayrı ayrı koşar:", "",
          "| Politika | Eylem dizisi aynı bölüm | Aynı adım | Kaçırılan arıza (float / sabit) | Toparlanma medyanı | "
          "Ham öneri ihlali | T (arızasız) |", "|---|---|---|---|---|---|---|"]
    for name, c in r["closed_loop"].items():
        fl, fx = c["float"], c["fixed"]
        L.append(f"| {name} | {c['identical_episodes']:.4f} | {c['identical_steps']:.5f} | "
                 f"{fl['faults']['missed_rate']:.3f} / {fx['faults']['missed_rate']:.3f} | "
                 f"{fl['faults'].get('recovery_median', float('nan')):.1f} / {fx['faults'].get('recovery_median', float('nan')):.1f} | "
                 f"{fl['all']['violation_rate']:.3f} / {fx['all']['violation_rate']:.3f} | "
                 f"{fl['by_class']['NONE']['T_mean']:.2f} / {fx['by_class']['NONE']['T_mean']:.2f} |")
    L.append("")
    open(os.path.join(OUT, "sim_fx.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
