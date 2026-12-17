"""Merge one dec_closed.sh RESULT into docs/decision/sonuclar/closed_loop_rtl.json (called by scripts/dec_closed.sh).

    python3 sw/decision/cl_record.py <result.txt> <model> <policy>
"""
import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def main():
    res, model, pol = sys.argv[1:4]
    txt = open(res).read()
    m = re.search(r"RESULT dec_closed_top policy (\d+) scenarios (\d+) steps (\d+) errors (\d+) dec_cycles min (\d+) "
                  r"max (\d+) loop_step_max (\d+)", txt)
    ref = json.load(open(os.path.join(ROOT, "build", "decision", "cl", "scenarios.json"))).get("summary", {})
    eng = pol in ("lm", "gru")
    key = f"{model}_{pol}" if eng else pol
    path = os.path.join(ROOT, "docs", "decision", "sonuclar", "closed_loop_rtl.json")
    allr = json.load(open(path)) if os.path.exists(path) else {}
    r = dict(model=model if eng else None, policy=pol, simulator="verilator",
             passed=bool(m) and int(m.group(4)) == 0 and "PASS" in txt)
    if m:
        r.update(scenarios=int(m.group(2)), steps=int(m.group(3)), errors=int(m.group(4)),
                 dec_cycles_min=int(m.group(5)), dec_cycles_max=int(m.group(6)), loop_step_max=int(m.group(7)))
    r.update(applied_hist=ref.get("applied_hist"), tokens_per_scenario=ref.get("tokens_per_scenario"),
             reference="sw/decision/cl_ref.py (sim_fx.FxPlant + integer policy + guard)")
    allr[key] = r
    json.dump(dict(sorted(allr.items())), open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
