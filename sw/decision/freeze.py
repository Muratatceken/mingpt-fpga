"""M3: freeze the policies compared in the final evaluation (WP3.7).

Applies the selection recorded in docs/decision/sonuclar/ablation_summary.json (ablation_report.py, rule of changelog
v0.2) and writes model/decision/frozen_v1/policies_v1.json with the sha256 of everything a decision depends on:
contract, changelog, selection record, rule/FSM code and RTL, engine and guard RTL, and per learned model the
checkpoint, training record, training corpus, calibration indices, the INT8 program and every engine image.
The checkpoints and training records are copied to model/decision/frozen_v1/.

    python3 freeze.py            # write the frozen set
    python3 freeze.py --check    # + re-export every learned model under a scratch name; image hashes must match
The commit of policies_v1.json is the pre-registration timestamp of M3. No test data is read.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

from contract import ROOT, contract_hash

FROZEN = os.path.join(ROOT, "model", "decision", "frozen_v1")
IMAGES = ("prog.mem", "weights.mem", "wbin.mem", "params.mem", "tables.mem", "luts.mem", "exp.mem", "zoo_pkg.sv",
          "tv.txt")
CODE = {"policies.py": "sw/decision/policies.py", "guard.py": "sw/decision/guard.py",
        "tokenizer.py": "sw/decision/tokenizer.py", "contract_v0.json": "sw/decision/spec/contract_v0.json",
        "quant.py": "sw/zoo/quant.py", "ir.py": "sw/zoo/ir.py", "export_hw.py": "sw/zoo/export_hw.py",
        "export_dec.py": "sw/decision/export_dec.py", "zoo_core.sv": "rtl/zoo/zoo_core.sv",
        "dec_policies.sv": "rtl/decision/dec_policies.sv", "dec_guard.sv": "rtl/decision/dec_guard.sv",
        "dec_pkg.sv": "rtl/decision/dec_pkg.sv", "decision_top.sv": "rtl/decision/decision_top.sv"}


def sha(path):
    with open(os.path.join(ROOT, path), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def git_rev():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def learned_set(sel):
    """(name, family, seed, run path, export name, hs16) of every frozen learned model."""
    out = []
    for fam in ("lm", "gru"):
        ver = sel["frozen"][fam]
        h16 = fam == "gru" and sel["frozen"]["gru_hs16"]
        for s in (0, 1, 2):
            run = f"model/decision/{fam}_s{s}" if ver == "v1" else f"model/decision/runs/v2/{fam}_lr0.001_s{s}"
            exp = f"{fam}_s{s}" if ver == "v1" else f"{fam}_v2_s{s}"
            if h16:
                exp += "_h16"
            out.append(dict(name=f"{fam}_s{s}", family=fam, seed=s, version=ver, run=run, export=exp, hs16=bool(h16)))
    return out


def reexport(m):
    """export again under a scratch name and compare every image hash with the frozen export."""
    tmp = f"frzchk_{m['export']}"
    cmd = [sys.executable, "export_dec.py", "--run", m["run"], "--name", tmp, "--nagree", "8", "--jobs", "1"]
    if m["hs16"]:
        cmd.append("--hs16")
    subprocess.run(cmd, cwd=os.path.join(ROOT, "sw", "decision"), check=True, stdout=subprocess.DEVNULL)
    res = {}
    for f in IMAGES:
        a, b = os.path.join("mem", "decision", m["export"], f), os.path.join("mem", "decision", tmp, f)
        if not os.path.exists(os.path.join(ROOT, a)):
            continue
        if f == "zoo_pkg.sv":          # MEM_PATH names the export directory; everything else must be identical
            ta = open(os.path.join(ROOT, a)).read()
            tb = open(os.path.join(ROOT, b)).read().replace(f"mem/decision/{tmp}", f"mem/decision/{m['export']}")
            res[f] = ta == tb
        else:
            res[f] = sha(a) == sha(b)
    qa, qb = (os.path.join("build", "decision", f"{n}.qprog.pkl") for n in (m["export"], tmp))
    shutil.rmtree(os.path.join(ROOT, "mem", "decision", tmp))
    os.remove(os.path.join(ROOT, qb))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    sel_path = "docs/decision/sonuclar/ablation_summary.json"
    sel = json.load(open(os.path.join(ROOT, sel_path)))
    os.makedirs(FROZEN, exist_ok=True)
    rec = dict(frozen="M3 v1", created=time.strftime("%Y-%m-%d %H:%M"), git_parent=git_rev(),
               contract_sha256=contract_hash(), changelog_sha256=sha("sw/decision/spec/changelog.json"),
               selection=dict(rule="changelog v0.2", record=sel_path, record_sha256=sha(sel_path),
                              decision=sel["frozen"]),
               code={k: sha(v) for k, v in CODE.items()},
               fixed=dict(rule="policies.RulePolicy / rtl dec_rule", fsm="policies.FSMPolicy (v0=False) / rtl dec_fsm"),
               learned=[])
    for m in learned_set(sel):
        src_pt, src_js = m["run"] + ".pt", m["run"] + ".json"
        dst = f"model/decision/frozen_v1/{m['name']}"
        shutil.copyfile(os.path.join(ROOT, src_pt), os.path.join(ROOT, dst + ".pt"))
        shutil.copyfile(os.path.join(ROOT, src_js), os.path.join(ROOT, dst + ".json"))
        tr = json.load(open(os.path.join(ROOT, src_js)))
        ex = json.load(open(os.path.join(ROOT, "mem", "decision", m["export"], "export.json")))
        assert ex["run"] == m["run"], (ex["run"], m["run"])
        assert bool(ex.get("hs16")) == m["hs16"]
        img = {f: sha(os.path.join("mem", "decision", m["export"], f)) for f in IMAGES
               if os.path.exists(os.path.join(ROOT, "mem", "decision", m["export"], f))}
        q = os.path.join("build", "decision", f"{m['export']}.qprog.pkl")
        rec["learned"].append(dict(
            m, checkpoint=dst + ".pt", checkpoint_sha256=sha(dst + ".pt"), train_record_sha256=sha(dst + ".json"),
            train_X_sha256=tr["train_X_sha256"], train_data=tr.get("data", "train"), device=tr.get("device"),
            params=tr["params"], val_pair_acc=tr["val"]["pair_acc"],
            calibration_indices_sha256=ex["calibration"]["indices_sha256"], qprog_sha256=sha(q),
            images=img, agreement_val={k: v for k, v in ex["agreement_val"].items() if k != "disagreements"}))
    if a.check:
        ok = True
        for m in rec["learned"]:
            r = reexport(m)
            m["reexport_identical"] = r
            ok &= all(r.values())
            print(m["export"], "re-export identical" if all(r.values()) else f"DIFFERENT {r}", flush=True)
        rec["reexport_check"] = dict(all_identical=bool(ok), date=time.strftime("%Y-%m-%d %H:%M"))
    json.dump(rec, open(os.path.join(FROZEN, "policies_v1.json"), "w"), indent=1)
    print(json.dumps(dict(decision=sel["frozen"], learned=[m["export"] for m in rec["learned"]],
                          reexport=rec.get("reexport_check")), indent=1))
    if a.check and not rec["reexport_check"]["all_identical"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
