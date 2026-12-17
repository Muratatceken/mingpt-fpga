"""Differential verification of the integer policies (WP4.6, D4.6): three independent implementations of the engine,
    Python  sw/zoo/quant.IntRunner          (the integer specification; golden logits)
    C       sw/c/zoo_run.c + zoo_step.h     (the CPU baseline and the soft-core firmware's engine)
    RTL     rtl/zoo/zoo_core.sv             (Verilator, the specialised build used on the board)
compared on all 64 logits of every token, per model.

    python3 diffverify.py [models ...]      (default: the frozen set of docs/decision/sonuclar/ablation_summary.json,
                                             else lm_s0..2 gru_s0..2)
        -> build/decision/diff/<model>_tv.txt, docs/decision/sonuclar/diffverify.json, docs/decision/D4.6_diferansiyel_dogrulama.md
Vector classes per model (validation data only, never the test split):
    directed    BOS alone; every token once; invalid-sample tokens; extreme bins; the step pattern held at one bin;
                a stream that crosses the engine context exactly (T + 8 tokens)
    random      uniform random tokens (BOS first), lengths 2..300 (some past T)
    trajectory  decision token streams of validation scenarios up to their decision step
    long        one continuous 1000-token stream of consecutive validation scenarios (ring buffer, T = 256)
"""
import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "zoo"))
from quant import IntRunner  # noqa: E402

from contract import ACT_BASE, BOS, I_BASE, I_INV, MODE_BASE, ROOT, T_BASE, T_INV, V_BASE, V_INV  # noqa: E402
from long_tv import stream  # noqa: E402
from train_policy import load_val  # noqa: E402

OUT = os.path.join(ROOT, "build", "decision", "diff")
N_RANDOM, N_TRAJ = 16, 32


def sequences(T, seed=0):
    rng = np.random.default_rng(seed)
    S = []
    S.append(("directed", [BOS]))
    S.append(("directed", [BOS] + list(range(64))))
    S.append(("directed", [BOS] + [V_INV, I_INV, T_INV, MODE_BASE + 0, ACT_BASE + 2] * 6))
    S.append(("directed", [BOS] + [V_BASE, I_BASE, T_BASE, MODE_BASE + 2, ACT_BASE + 3] * 6))
    S.append(("directed", [BOS] + [V_INV - 1, I_INV - 1, T_INV - 1, MODE_BASE + 1, ACT_BASE + 1] * 6))
    S.append(("directed", [BOS] + [V_BASE + 8, I_BASE + 4, T_BASE + 2, MODE_BASE, ACT_BASE] * 20))
    S.append(("directed", [BOS] + [int(x) for x in rng.integers(0, 64, T + 7)]))
    for _ in range(N_RANDOM):
        n = int(rng.integers(2, 301))
        S.append(("random", [BOS] + [int(x) for x in rng.integers(0, 64, n - 1)]))
    seq, _, _, meta = load_val()
    for j in rng.choice(len(meta), N_TRAJ, replace=False):
        end = 4 + 5 * meta[int(j)]["t0"] + 1
        S.append(("trajectory", [int(v) for v in seq[int(j), :end + 1]]))
    S.append(("long", stream(1000, 1)))
    return S


def write_tv(q, S, path):
    with open(path, "w") as f:
        f.write(f"{len(S)} {q.V}\n")
        for _, toks in S:
            ir = IntRunner(q)
            f.write(f"{len(toks)}\n")
            for t, tk in enumerate(toks):
                lg = np.asarray(ir.step(tk, t)).astype(np.int64)
                f.write(f"{tk} " + " ".join(str(int(x)) for x in lg) + "\n")


def run(cmd, env=None):
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")), None)
    if line is None:
        raise RuntimeError(f"{cmd}: no RESULT\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return line


def parse(line):
    import re
    kv = dict(re.findall(r"(\w+) (-?\d+(?:\.\d+)?)", line))
    return {k: (float(v) if "." in v else int(v)) for k, v in kv.items()}


def models_default():
    p = os.path.join(ROOT, "docs", "decision", "sonuclar", "ablation_summary.json")
    fr = json.load(open(p)).get("frozen", {}) if os.path.exists(p) else {}
    out = []
    for fam in ("lm", "gru"):
        tag = "" if fr.get(fam, "v1") == "v1" else f"_{fr[fam]}"
        suf = "_h16" if fam == "gru" and fr.get("gru_hs16") else ""
        out += [f"{fam}{tag}_s{s}{suf}" for s in range(3)]
    return out


def main():
    models = sys.argv[1:] or models_default()
    os.makedirs(OUT, exist_ok=True)
    env = dict(os.environ, PATH="/opt/homebrew/bin:" + os.environ.get("PATH", ""))
    xsdk = subprocess.run(["xcode-select", "-p"], capture_output=True, text=True).stdout.strip()
    if xsdk and sys.platform == "darwin":
        env.setdefault("SDKROOT", f"{xsdk}/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk")
    cbin = os.path.join(OUT, "zoo_run")
    subprocess.run(["cc", "-O2", "-std=c99", "-o", cbin, "sw/c/zoo_run.c"], cwd=ROOT, check=True, env=env)
    res = dict(implementations=dict(python="sw/zoo/quant.py IntRunner", c="sw/c/zoo_run.c + sw/c/zoo_step.h",
                                    rtl="rtl/zoo/zoo_core.sv (Verilator, specialised)"), models={})
    for m in models:
        t0 = time.time()
        q = pickle.load(open(os.path.join(ROOT, "build", "decision", f"{m}.qprog.pkl"), "rb"))
        S = sequences(q.T)
        tv = os.path.join(OUT, f"{m}_tv.txt")
        write_tv(q, S, tv)
        cls = {}
        for c, toks in S:
            d = cls.setdefault(c, dict(sequences=0, tokens=0, past_T=0))
            d["sequences"] += 1
            d["tokens"] += len(toks)
            d["past_T"] += int(len(toks) > q.T)
        ntok = sum(len(t) for _, t in S)
        c_res = parse(run([cbin, f"mem/decision/{m}", "--tv", tv, "--reps", "1"], env))
        r_res = parse(run(["scripts/zoo_sim.sh", f"mem/decision/{m}", str(len(S)), "spec"], dict(env, TV=tv)))
        res["models"][m] = dict(classes=cls, tokens=ntok, logits=ntok * q.V, C=c_res, RTL=r_res,
                                bit_exact=c_res.get("errors", 1) == 0 and r_res.get("errors", 1) == 0
                                and c_res.get("steps") == ntok and r_res.get("steps") == ntok,
                                seconds=round(time.time() - t0))
        print(m, json.dumps(res["models"][m]), flush=True)
    res["all_bit_exact"] = all(v["bit_exact"] for v in res["models"].values())
    res["unexplained_mismatches"] = sum(v["C"].get("errors", 0) + v["RTL"].get("errors", 0) for v in res["models"].values())
    json.dump(res, open(os.path.join(ROOT, "docs", "decision", "sonuclar", "diffverify.json"), "w"), indent=1)
    write_md(res)
    sys.exit(0 if res["all_bit_exact"] else 1)


def th(v):
    return f"{v:,}".replace(",", ".")


def write_md(r):
    L = ["# D4.6 Diferansiyel doğrulama", "",
         "*Üreten: `sw/decision/diffverify.py` (`make dec-diffverify`); sayılar `docs/decision/sonuclar/diffverify.json`'dan.*", "",
         "Motorun üç bağımsız gerçeklemesi her tokenın 64 logitinin hepsinde karşılaştırılır: Python `IntRunner` "
         "(tamsayı belirtimi, altın değerler), C yorumlayıcı (`zoo_run.c` + `zoo_step.h`; yumuşak çekirdek yazılımının "
         "motoru da budur) ve RTL (`zoo_core.sv`, Verilator, kartta kullanılan özelleştirilmiş yapı). Vektörler yalnız "
         "doğrulama verisinden ve üretilmiş token akışlarından gelir; test bölümü okunmaz.", "",
         "| Model | Yönlendirilmiş | Rastgele | Yörünge | Uzun akış | Token | Logit | T'yi aşan dizi | C hata | RTL hata |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for m, v in r["models"].items():
        c = v["classes"]
        past = sum(x["past_T"] for x in c.values())
        L.append(f"| {m} | " + " | ".join(f"{c[k]['sequences']} dizi / {th(c[k]['tokens'])} token" for k in
                                         ("directed", "random", "trajectory", "long")) +
                 f" | {th(v['tokens'])} | {th(v['logits'])} | {past} | {v['C']['errors']} | {v['RTL']['errors']} |")
    L += ["", f"**Sonuç:** açıklanmamış uyuşmazlık sayısı {r['unexplained_mismatches']}; "
          f"{'bütün modellerde üç gerçekleme bit düzeyinde aynı' if r['all_bit_exact'] else 'UYUŞMAZLIK VAR'}.", "",
          "**Karar yolu düzeyindeki ek denetimler** (ayrı betikler, sonuçları `docs/decision/sonuclar/` altında): "
          "`decision_top` ile `hw_ref.py` (24 yönlendirilmiş senaryo; politika başına iz sözcüğü ve hash), sürekli akış "
          "(`long_stream.json`), yumuşak çekirdek yazılımı (`model/decision/softcore.json`), kapalı döngü "
          "(`dec_closed_top` ile `cl_ref.py`; çevrimler D4.7, `model/decision/hw_report.json`) ve kapı düzeyi netlist simülasyonları (`model/decision/hw.json`).", ""]
    open(os.path.join(ROOT, "docs", "decision", "D4.6_diferansiyel_dogrulama.md"), "w").write("\n".join(L))
    print("\n".join(L[6:]))


if __name__ == "__main__":
    main()
