"""H3 soft-core baseline report (WP4.5): build/softcore/<tag>/ -> model/decision/softcore.json, docs/decision/sonuclar/softcore.md

    python3 sc_report.py [--lm lm_s0] [--gru <frozen GRU s0 export>]

Per configuration (policy x timer interrupt), from scripts/sc_sim.sh runs:
  - agreement with sw/decision/hw_ref.py (every trace word and episode hash; tb/tb_sc.sv),
  - decision cycles and instructions (rdcycle/rdinstret in sw/riscv/fw.c from reading the observation to the guard's
    action -- the span decision_top reports as dec_cycles), CPI, cycles by step index (position table),
  - latency at 25 and 100 MHz against the 10 ms budget of D1.5 (250 000 / 1 000 000 cycles),
  - the timer-interrupt effect: Mann-Whitney U and Brown-Forsythe (Levene, median) on per-decision cycles, the tests
    H3 prescribes for MicroBlaze V b1/b2, here on the open PicoRV32 proxy,
  - the hardware decision path (decision_top, Verilator) for the same policies, from the finalize logs.
"""
import argparse
import json
import os
import re
import subprocess
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SC = os.path.join(ROOT, "build", "softcore")
BUDGET_MS = 10.0                      # D1.5: decision time <= 10 ms
CLOCKS = (25, 100)                    # MHz: open-source placement clock, V3 target
TICK_CYCLES = 25000                   # scripts/sc_sim.sh: timer interrupt every 1 ms at 25 MHz (IRQ builds)
POLICIES = ("rule", "fsm", "gru", "lm")


def tag(pol, model, irq):
    return f"{pol}_{model}_irq{irq}" if pol in ("lm", "gru") else f"{pol}_irq{irq}"


def describe(x):
    x = np.asarray(x, dtype=np.int64)
    return dict(n=int(x.size), min=int(x.min()), max=int(x.max()), mean=round(float(x.mean()), 1),
                median=float(np.median(x)), p99=float(np.percentile(x, 99)), std=round(float(x.std(ddof=1)), 2),
                range=int(x.max() - x.min()))


def fw_size(elf):
    out = subprocess.run(["riscv64-elf-size", elf], capture_output=True, text=True, check=True,
                         env=dict(os.environ, PATH="/opt/homebrew/bin:" + os.environ.get("PATH", ""))).stdout
    t, d, b = (int(v) for v in out.splitlines()[1].split()[:3])
    return dict(text=t, data=d, bss=b)


def load_run(pol, model, irq):
    d = os.path.join(SC, tag(pol, model, irq))
    log = os.path.join(d, "sim.log")
    if not os.path.exists(log):
        return None
    txt = open(log).read()
    m = re.search(r"RESULT softcore irq (\d) scenarios (\d+) steps (\d+) errors (\d+).* ticks (\d+)", txt)
    assert m, log
    irq_l, ns, steps, err, ticks = (int(g) for g in m.groups())
    assert irq_l == irq
    cyc = np.loadtxt(os.path.join(d, "cycles.txt"), dtype=np.int64, ndmin=2)
    assert len(cyc) == steps, (log, len(cyc), steps)
    s, k, dc, di, sc = cyc.T
    by_k = {}
    for kk in np.unique(k):
        v = dc[k == kk]
        by_k[int(kk)] = dict(min=int(v.min()), max=int(v.max()), mean=round(float(v.mean()), 1))
    spread = max((b["max"] - b["min"]) / b["mean"] for b in by_k.values())
    r = dict(policy=pol, model=model if pol in ("lm", "gru") else None, irq=irq, scenarios=ns, steps=steps,
             errors=err, passed=err == 0 and "PASS" in txt, timer_ticks=ticks,
             dec_cycles=describe(dc), dec_instr=describe(di), cpi=round(float(dc.sum() / di.sum()), 3),
             step_cycles=describe(sc), position_spread=round(float(spread), 5),
             latency_ms={f"{f}MHz": dict(mean=round(float(dc.mean()) / (f * 1e3), 4),
                                          max=round(float(dc.max()) / (f * 1e3), 4)) for f in CLOCKS},
             within_budget={f"{f}MHz": bool(dc.max() <= BUDGET_MS * f * 1e3) for f in CLOCKS},
             firmware=fw_size(os.path.join(d, "fw.elf")))
    r["_dc"] = dc
    r["by_step"] = by_k
    return r


def rtl_cycles(lm, gru):
    """decision_top (hardware decision path) cycles per decision: build/decision/cycles/<model>_<policy>_24x48.txt
    (scripts/dec_top.sh), else the RESULT lines of the Verilator finalize logs (min/max only)."""
    res = {}
    for pol, model in (("rule", lm), ("fsm", lm), ("gru", gru), ("lm", lm)):
        p = os.path.join(ROOT, "build", "decision", "cycles", f"{model}_{pol}_24x48.txt")
        if os.path.exists(p):
            c = np.loadtxt(p, dtype=np.int64, ndmin=2)[:, 2]
            res[pol] = dict(source=os.path.relpath(p, ROOT), model=model if pol in ("lm", "gru") else None,
                            scenarios=24, steps=int(len(c)), errors=None, min=int(c.min()), max=int(c.max()),
                            median=float(np.median(c)))
    rx = re.compile(r"\[(\w+)\] RESULT decision_top policy (\d) scenarios (\d+) steps (\d+) errors (\d+) "
                    r"dec_cycles min (\d+) max (\d+)")
    for f in ("finalize_rulefsm.log", "finalize_gru.log", "finalize_lm.log"):
        p = os.path.join(ROOT, "build", "decision", f)
        if not os.path.exists(p):
            continue
        for m in rx.finditer(open(p).read()):
            name, pid, ns, st, err, mn, mx = m.groups()
            pol = {"rule": "rule", "fsm": "fsm", lm: "lm", gru: "gru"}.get(name)
            if pol and pol not in res:
                res[pol] = dict(source=f"build/decision/{f}", model=name if pol in ("lm", "gru") else None,
                                scenarios=int(ns), steps=int(st), errors=int(err), min=int(mn), max=int(mx))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm", default="lm_s0")
    fr = json.load(open(os.path.join(ROOT, "docs", "decision", "sonuclar", "ablation_summary.json")))["frozen"]
    ap.add_argument("--gru", default="gru_s0" if fr["gru"] == "v1" else f"gru_{fr['gru']}_s0")
    a = ap.parse_args()
    models = {"lm": a.lm, "gru": a.gru}
    runs = {}
    for pol in POLICIES:
        for irq in (0, 1):
            r = load_run(pol, models.get(pol), irq)
            if r is not None:
                runs[tag(pol, models.get(pol), irq)] = r
    if not runs:
        sys.exit("no soft-core runs under build/softcore (scripts/sc_sim.sh, scripts/sc_all.sh)")
    rtl = rtl_cycles(a.lm, a.gru)
    irq_eff, comp = {}, {}
    for pol in POLICIES:
        r0, r1 = runs.get(tag(pol, models.get(pol), 0)), runs.get(tag(pol, models.get(pol), 1))
        if r0 and r1:
            x0, x1 = r0["_dc"], r1["_dc"]
            u = stats.mannwhitneyu(x1, x0, alternative="two-sided")
            bf = stats.levene(x1, x0, center="median")
            irq_eff[pol] = dict(median_delta=float(np.median(x1) - np.median(x0)), max_delta=int(x1.max() - x0.max()),
                                std_irq0=r0["dec_cycles"]["std"], std_irq1=r1["dec_cycles"]["std"],
                                mann_whitney_p=float(u.pvalue), brown_forsythe_p=float(bf.pvalue),
                                same_steps=bool(len(x0) == len(x1)))
        if pol in rtl:
            for irq, r in ((0, r0), (1, r1)):
                if r:
                    comp[f"{pol}_irq{irq}"] = dict(rtl_max=rtl[pol]["max"], soft_max=r["dec_cycles"]["max"],
                                                   worst_case_ratio=round(r["dec_cycles"]["max"] / rtl[pol]["max"], 1),
                                                   rtl_range=rtl[pol]["max"] - rtl[pol]["min"],
                                                   soft_range=r["dec_cycles"]["range"])
    for r in runs.values():
        del r["_dc"]
    out = dict(
        what="H3 soft-core baseline (WP4.5): bare-metal RV32IM decision firmware on PicoRV32, Verilator; "
             "open-source proxy of MicroBlaze V b2 (irq0: no interrupts) and b1 (irq1: 1 ms timer interrupt, no cache)",
        core=dict(name="PicoRV32", source="third_party/picorv32/SOURCE.md",
                  config="RV32IM, ENABLE_FAST_MUL, ENABLE_DIV, BARREL_SHIFTER, counters; 256 KB RAM with one wait state"),
        firmware=dict(source=["sw/riscv/fw.c", "sw/riscv/start.S", "sw/c/zoo_step.h"], cflags="-march=rv32im -O2",
                      engine="sw/c/zoo_step.h step() with int32 accumulators (the C reference, bit-exact)"),
        budget=dict(ms=BUDGET_MS, cycles={f"{f}MHz": int(BUDGET_MS * f * 1e3) for f in CLOCKS}, source="D1.5"),
        timer_tick_cycles=TICK_CYCLES, runs=runs, irq_effect=irq_eff, rtl=rtl, rtl_vs_soft=comp,
        all_bit_exact=all(r["passed"] for r in runs.values()))
    p = os.path.join(ROOT, "model", "decision", "softcore.json")
    json.dump(out, open(p, "w"), indent=1)
    write_md(out)
    print(p)
    for t, r in runs.items():
        print(f"{t:24s} pass {r['passed']}  steps {r['steps']:5d}  dec_cycles mean {r['dec_cycles']['mean']:>12} "
              f"max {r['dec_cycles']['max']:>10}  CPI {r['cpi']}")


def th(v):
    return f"{v:,.0f}".replace(",", ".")


def write_md(o):
    L = ["# Yumuşak çekirdek tabanı (WP4.5, H3)", "",
         "*Üreten: `sw/riscv/sc_report.py` (`make dec-softcore`); sayıların hepsi `model/decision/softcore.json`'dan.*", "",
         "**Ne ölçüldü.** Karar yolu (gözlem okuma, tokenlaştırıcı, politika, maskeli argmax, guard) bare-metal RV32IM C "
         "olarak PicoRV32'de koşar (`sw/riscv/fw.c`; motor politikaları C referansıyla aynı `step()`'i kullanır). "
         "Verilator'da her iz sözcüğü ve bölüm hash'i `hw_ref.py` ile karşılaştırılır. Karar çevrimi, gözlemin "
         "okunmasından guard'ın eylemine kadar `rdcycle` farkıdır; `decision_top`'un `dec_cycles` sayacı donanımda "
         "aynı aralığı ölçer. Kesmesiz yapılandırma MicroBlaze V b2'nin, 1 ms zamanlayıcı kesmeli yapılandırma b1'in "
         "açık kaynak vekilidir (önbellek yok; tek bekleme durumlu RAM). MicroBlaze V ölçümünün kendisi Vivado/Vitis "
         "gerektirir ve Mac'te yapılamaz.", "",
         "| Yapılandırma | Senaryo × adım | hw_ref ile aynı | Karar çevrimi (ort.) | En kötü | Komut (ort.) | CPI "
         "| 25 MHz en kötü (ms) | 100 MHz en kötü (ms) | ≤ 10 ms (100 MHz) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for t, r in o["runs"].items():
        c = r["dec_cycles"]
        L.append(f"| {t} | {r['scenarios']} × {r['steps'] // r['scenarios']} | {'evet' if r['passed'] else 'HAYIR'} "
                 f"| {th(c['mean'])} | {th(c['max'])} | {th(r['dec_instr']['mean'])} | {r['cpi']} "
                 f"| {r['latency_ms']['25MHz']['max']} | {r['latency_ms']['100MHz']['max']} "
                 f"| {'evet' if r['within_budget']['100MHz'] else 'hayır'} |")
    if o["rtl_vs_soft"]:
        L += ["", "**Donanım karar yolu ile karşılaştırma** (`decision_top`, aynı politika; en kötü durum çevrimi):", "",
              "| Politika | RTL en kötü | RTL aralık (maks − min) | Yumuşak çekirdek en kötü | Aralık | Oran |",
              "|---|---|---|---|---|---|"]
        for k, c in o["rtl_vs_soft"].items():
            L.append(f"| {k} | {th(c['rtl_max'])} | {th(c['rtl_range'])} | {th(c['soft_max'])} | {th(c['soft_range'])} "
                     f"| {c['worst_case_ratio']}× |")
    if o["irq_effect"]:
        L += ["", "**Kesmenin etkisi** (irq1 − irq0, aynı adımlar; Mann–Whitney U ve Brown–Forsythe, çift yönlü):", "",
              "| Politika | Medyan farkı | En kötü farkı | Std irq0 | Std irq1 | MWU p | BF p |", "|---|---|---|---|---|---|---|"]
        for k, e in o["irq_effect"].items():
            L.append(f"| {k} | {e['median_delta']:.0f} | {e['max_delta']} | {e['std_irq0']} | {e['std_irq1']} "
                     f"| {e['mann_whitney_p']:.3g} | {e['brown_forsythe_p']:.3g} |")
    L += ["", "**Konum tablosu.** Motor politikalarında karar çevrimi adım indeksine göre neredeyse sabittir; "
          "aynı adım indeksinde senaryolar arası en büyük göreli fark: " +
          ", ".join(f"{t} {r['position_spread']:.2e}" for t, r in o["runs"].items()) +
          ". Bu yüzden test senaryolarının H3 değerleri ölçülen konum tablosundan (`runs.*.by_step`) hesaplanabilir; "
          "binlerce senaryonun çekirdek simülasyonu gerekmez.", "",
          "**Sınırlılıklar.** (i) PicoRV32 boru hatlı değildir (CPI yaklaşık 4–6); MicroBlaze V'in 5 aşamalı boru hattı "
          "ve önbelleği çevrim sayısını birkaç kat düşürebilir, bu yüzden oranlar MicroBlaze V için üst sınır "
          "niteliğindedir. (ii) Motor politikaları genel bir mikro program yorumlayıcısıyla koşar (C referansı, "
          "bit düzeyinde aynı); GEMV iç döngüsü dört çıkışı yazmaçta tutar, elle yazılmış birleştirici yoktur. "
          "(iii) RTL sayıları Verilator'daki `decision_top` koşusundandır (25 MHz'te yerleşimi kapanan tasarım).", ""]
    p = os.path.join(ROOT, "docs", "decision", "sonuclar", "softcore.md")
    open(p, "w").write("\n".join(L))


if __name__ == "__main__":
    main()
