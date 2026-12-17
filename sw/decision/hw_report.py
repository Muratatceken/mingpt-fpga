"""D4.7 hardware report: every final configuration on the same device (XC7A100T-1, Nexys A7-100T), the same
constraint (25 MHz) and the same open-source flow (Yosys synth_xilinx -nodsp -> nextpnr-himbaechel -> gate-level
netlist simulation), from the records of scripts/dec_hw_all.sh.

    python3 hw_report.py [--lm lm_s0] [--gru gru_s0]
        -> model/decision/hw_report.json, docs/decision/D4.7_donanim_raporu.md
Inputs: model/decision/hw.json (yosys / pnr / netlist_sim per tag), build/decision/hw_all.log (decision cycles of the
RTL reference runs), model/decision/softcore.json (soft-core cycles).  Power: the open-source flow has no power
estimator; the report says so instead of giving a number (Vivado report_power: Windows scripts, S8).
"""
import argparse
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CLK = 25.0
BUDGET = 250000                                   # 10 ms at 25 MHz (D1.5)


def jl(*p):
    path = os.path.join(ROOT, *p)
    return json.load(open(path)) if os.path.exists(path) else {}


def util(pnr, key):
    v = pnr.get("utilization", {}).get(key)
    return int(v.split("/")[0]) if v else 0


def cycles_from_log():
    """RESULT lines of the RTL reference runs in hw_all.log: (model, policy, kind) -> (min, max)."""
    out = {}
    p = os.path.join(ROOT, "build", "decision", "hw_all.log")
    if not os.path.exists(p):
        return out
    rx = re.compile(r"^\[(\S+) (\w+)( cl)?\] RESULT (?:decision_top|dec_closed_top) policy \d+ scenarios (\d+) steps (\d+) "
                    r"errors (\d+) dec_cycles min (\d+) max (\d+)(?: loop_step_max (\d+))?")
    for line in open(p):
        m = rx.match(line.strip())
        if m:
            mod, pol, cl, ns, st, err, mn, mx, loop = m.groups()
            out[(mod, pol, "cl" if cl else "open")] = dict(scenarios=int(ns), steps=int(st), errors=int(err),
                                                           min=int(mn), max=int(mx),
                                                           loop_step_max=int(loop) if loop else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm", default="lm_s0")
    ap.add_argument("--gru", default="gru_s0")
    a = ap.parse_args()
    hw = jl("model", "decision", "hw.json")
    sc = jl("model", "decision", "softcore.json")
    cyc = cycles_from_log()
    rows = []

    def add(name, kind, tag, cyc_rec=None, cyc_soft=None):
        h = hw.get(tag, {})
        pnr, nl = h.get("pnr", {}), h.get("netlist_sim", {})
        r = dict(config=name, kind=kind, tag=tag, lut=util(pnr, "SLICE_LUTX"), ff=util(pnr, "SLICE_FFX"),
                 ramb36=util(pnr, "RAMB36E1_RAMB36E1"), ramb18=util(pnr, "RAMB18E1_RAMB18E1"),
                 carry4=util(pnr, "CARRY4"), fmax_mhz=pnr.get("fmax_mhz"), met_25=pnr.get("met"),
                 bitstream=pnr.get("bit"), netlist_pass=nl.get("passed"), netlist_scen=nl.get("matched"),
                 netlist_cycles=nl.get("cycles"))
        if cyc_rec:
            r.update(dec_min=cyc_rec["min"], dec_max=cyc_rec["max"], rtl_errors=cyc_rec["errors"],
                     rtl_steps=cyc_rec["steps"], loop_step_max=cyc_rec.get("loop_step_max"))
        if cyc_soft:
            r.update(dec_min=cyc_soft["min"], dec_max=cyc_soft["max"], rtl_errors=0, rtl_steps=cyc_soft["n"])
        if "dec_max" in r:
            r["latency_us_25"] = round(r["dec_max"] / CLK, 2)
            if r["fmax_mhz"]:
                r["latency_us_fmax"] = round(r["dec_max"] / r["fmax_mhz"], 2)
            r["within_10ms_25"] = r["dec_max"] <= BUDGET
        rows.append(r)

    for p, m in (("lm", a.lm), ("gru", a.gru), ("rule", a.lm), ("fsm", a.lm)):
        add(f"{p.upper() if p in ('lm', 'gru') else p} (açık döngü)", "open", f"{m}_{p}", cyc.get((m, p, "open")))
    for irq in (0, 1):
        run = sc.get("runs", {}).get(f"fsm_irq{irq}")
        add(f"yumuşak çekirdek, FSM, irq{irq}", "softcore", f"softcore_irq{irq}",
            cyc_soft=run["dec_cycles"] if run else None)
    for p, m in (("lm", a.lm), ("gru", a.gru), ("rule", a.lm), ("fsm", a.lm)):
        add(f"{p.upper() if p in ('lm', 'gru') else p} (kapalı döngü)", "closed", f"{m}_{p}_cl", cyc.get((m, p, "cl")))
    soft_eng = {}
    for k in ("lm", "gru"):
        run = sc.get("runs", {}).get(f"{k}_{a.lm if k == 'lm' else a.gru}_irq0")
        if run:
            soft_eng[k] = dict(dec_mean=run["dec_cycles"]["mean"], dec_max=run["dec_cycles"]["max"],
                               latency_ms_25=run["latency_ms"]["25MHz"]["max"])
    yosys = {k: v["yosys"] for k, v in hw.items() if "yosys" in v}
    out = dict(device="xc7a100tcsg324-1 (Nexys A7-100T)", clock_mhz=CLK,
               flow="Yosys synth_xilinx -flatten -nodsp; nextpnr-himbaechel (xc7); gate-level simulation of the "
                    "synthesised netlist (Verilator, Yosys cells_sim)",
               power="not estimated: the open-source flow has no power model (Vivado report_power in the S8 Windows "
                     "scripts)", rows=rows, softcore_engine=soft_eng, yosys_with_dsp=yosys)
    json.dump(out, open(os.path.join(ROOT, "model", "decision", "hw_report.json"), "w"), indent=1)
    write_md(out)
    print(os.path.join(ROOT, "docs", "decision", "D4.7_donanim_raporu.md"))


def f(v, nd=0):
    if v is None or v == "":
        return "–"
    if isinstance(v, bool):
        return "evet" if v else "hayır"
    if isinstance(v, float):
        return f"{v:.{nd}f}" if nd else f"{v:,.0f}".replace(",", ".")
    return f"{v:,}".replace(",", ".")


def write_md(o):
    L = ["# D4.7 Donanım raporu", "",
         "*Üreten: `sw/decision/hw_report.py` (`scripts/dec_hw_all.sh` sonunda); sayılar `model/decision/hw_report.json`'dan.*",
         "", f"Aygıt {o['device']}; kısıt {o['clock_mhz']:.0f} MHz; akış: {o['flow']}. Bütün yapılandırmalar aynı aygıt, "
         "kısıt ve akışla. DSP kullanılmadı (`-nodsp`): çarpıcılar LUT ve CARRY4 ile kurulur, bu yüzden LUT sayıları "
         "DSP'li Vivado akışından yüksek ve Fmax düşüktür. Karar çevrimi, gözlemin alınmasından guard'ın eylemine kadar "
         "(`dec_cycles`); yumuşak çekirdekte aynı aralık `rdcycle` ile ölçülür.", "",
         "| Yapılandırma | LUT | FF | RAMB36 | RAMB18 | CARRY4 | Fmax (MHz) | 25 MHz | Karar çevrimi (min–maks) | "
         "Gecikme 25 MHz (µs) | Netlist sim. |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in o["rows"]:
        dec = f"{f(r.get('dec_min'))}–{f(r.get('dec_max'))}" if "dec_max" in r else "–"
        nl = (f"{r['netlist_scen']}/24 yeşil" if r.get("netlist_pass") else "BAŞARISIZ") if r.get("netlist_pass") is not None else "–"
        L.append(f"| {r['config']} | {f(r['lut'])} | {f(r['ff'])} | {f(r['ramb36'])} | {f(r['ramb18'])} | {f(r['carry4'])} | "
                 f"{f(r['fmax_mhz'], 1)} | {f(r['met_25'])} | {dec} | {f(r.get('latency_us_25'), 2)} | {nl} |")
    if o["softcore_engine"]:
        L += ["", "**Yumuşak çekirdekte motor politikaları** (aynı PicoRV32 yapısı; yazılım `model/decision/softcore.json`):", "",
              "| Politika | Karar çevrimi (ort.) | En kötü | 25 MHz en kötü (ms) |", "|---|---|---|---|"]
        for k, v in o["softcore_engine"].items():
            L.append(f"| {k.upper()} | {f(v['dec_mean'])} | {f(v['dec_max'])} | {v['latency_ms_25']} |")
    if o["yosys_with_dsp"]:
        L += ["", "**Yosys, DSP çıkarımı açık** (yerleşim yok; `scripts/dec_synth.sh`):", "",
              "| Birim | LUT | FF | BRAM (36 Kb) | DSP | Mantık derinliği |", "|---|---|---|---|---|---|"]
        for k, v in sorted(o["yosys_with_dsp"].items()):
            L.append(f"| {k} | {f(v.get('lut'))} | {f(v.get('ff'))} | {v.get('bram', '–')} | {f(v.get('dsp'))} | {f(v.get('depth'))} |")
    L += ["", f"**Güç.** {o['power']}.", ""]
    open(os.path.join(ROOT, "docs", "decision", "D4.7_donanim_raporu.md"), "w").write("\n".join(L))


if __name__ == "__main__":
    main()
