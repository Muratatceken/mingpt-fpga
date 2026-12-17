"""Final evaluation (WP5.2-5.4, S9): frozen models -> H1/H2 open loop, closed loop, H3 latency, statistics.

    python3 final_eval.py --split val                        dry run on the validation split
    python3 final_eval.py --split test --confirm-open-test   the one opening of the test split

The test opening refuses unless (1) docs/decision/M1/onay.json records the advisor's M1 approval
({"m1_approved": true, "approver": ..., "date": ...}; written by the student, never by a script), (2) no tracked
file has uncommitted changes, (3) the test split was never opened (docs/decision/sonuclar/final_test/opened.json).
The opening stamp is written before any test file is read.  Every hash of model/decision/frozen_v1/policies_v1.json
(checkpoints, INT8 programs, engine images, contract, code) and of the split manifest is checked first.

Outputs: docs/decision/sonuclar/final_<split>/
    D5.2_traces.npz, D5.2_traces.json   every decision (scenario x method x seed), per-episode closed-loop metrics,
                                        per-decision cycles; sha256 in the json
    D5.3_istatistik.json, .md           H1: exact McNemar per seed, largest p, Holm over FSM/GRU/LM vs rule, 5 pp
                                        practical threshold; H2: pair-level logistic regression disc ~ LM x d +
                                        C(seed) on the in-window cells (d <= 16, D4 excluded), pair-clustered SE,
                                        two-sided; closed loop: Wilcoxon signed-rank on recovery time (Holm);
                                        H3: Mann-Whitney U and Brown-Forsythe, RTL vs soft-core b1 (Holm);
                                        pair-level bootstrap 95 % CIs; failure analysis by cell and D4
    D5.4_karsilastirma.md               quality x closed loop x hardware x latency (hw_report.json, softcore.json)
Protocol: docs/decision/D1.5 §5-6 and the hypotheses table of D1.2.  The soft-core is the PicoRV32 proxy of
MicroBlaze V (b1 = timer interrupt on, b2 = off; no cache in either) until the Vivado/Vitis runs exist.
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "zoo"))
from quant import IntRunner  # noqa: E402

import closed_loop as CL  # noqa: E402
from contract import ROOT, contract_hash  # noqa: E402
from evaluate_dec import token_policy  # noqa: E402
from freeze import CODE, FROZEN, git_rev, sha  # noqa: E402
from models_dec import build  # noqa: E402
from policies import FSMPolicy, RulePolicy  # noqa: E402
from train_policy import eval_pairs, load_val  # noqa: E402

ALPHA, PRACT = 0.05, 5.0
NBOOT = 2000
APPROVAL = os.path.join("docs", "decision", "M1", "onay.json")
STAMP = os.path.join("docs", "decision", "sonuclar", "final_test", "opened.json")
BOARD = (24, 48)                         # scenarios x steps of the cycle runs (scripts/dec_top.sh, sc_sim.sh)


def die(msg):
    print("final_eval: " + msg, file=sys.stderr)
    sys.exit(2)


def asha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def holm(ps):
    ps = np.asarray(ps, float)
    adj, run = np.empty(len(ps)), 0.0
    for i, j in enumerate(np.argsort(ps)):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = run
    return adj.tolist()


# ---------------------------------------------------------------- guard and integrity
def open_test_guard(a):
    if not a.confirm_open_test:
        die("the test split opens only with --confirm-open-test")
    path = os.path.join(ROOT, APPROVAL)
    if not os.path.exists(path):
        die(f"{APPROVAL} missing: the test split opens after the advisor's M1 approval")
    ap = json.load(open(path))
    if ap.get("m1_approved") is not True or not ap.get("approver") or not ap.get("date"):
        die(f"{APPROVAL} must hold m1_approved: true, approver and date")
    dirty = subprocess.check_output(["git", "status", "--porcelain", "-uno"], cwd=ROOT, text=True).strip()
    if dirty:
        die("uncommitted changes in tracked files; commit before opening the test split:\n" + dirty)
    st = os.path.join(ROOT, STAMP)
    os.makedirs(os.path.dirname(st), exist_ok=True)
    try:
        f = open(st, "x")
    except FileExistsError:
        die(f"the test split was already opened ({STAMP}); a second opening is refused")
    rec = dict(opened=time.strftime("%Y-%m-%d %H:%M:%S"), git=git_rev(), approval=ap, command=sys.argv,
               policies_v1_sha256=sha(os.path.join("model", "decision", "frozen_v1", "policies_v1.json")))
    json.dump(rec, f, indent=1)
    f.close()
    return rec


def verify_frozen():
    path = os.path.join(FROZEN, "policies_v1.json")
    if not os.path.exists(path):
        die("model/decision/frozen_v1/policies_v1.json missing (python3 freeze.py --check)")
    rec = json.load(open(path))
    bad = []
    if rec["contract_sha256"] != contract_hash():
        bad.append("contract")
    for k, p in CODE.items():
        if rec["code"].get(k) != sha(p):
            bad.append(p)
    if sha(rec["selection"]["record"]) != rec["selection"]["record_sha256"]:
        bad.append(rec["selection"]["record"])
    for m in rec["learned"]:
        if sha(m["checkpoint"]) != m["checkpoint_sha256"]:
            bad.append(m["checkpoint"])
        if sha(os.path.join("build", "decision", f"{m['export']}.qprog.pkl")) != m["qprog_sha256"]:
            bad.append(f"{m['export']}.qprog.pkl")
        for f, h in m["images"].items():
            if sha(os.path.join("mem", "decision", m["export"], f)) != h:
                bad.append(f"mem/decision/{m['export']}/{f}")
    if bad:
        die("frozen set changed: " + ", ".join(bad))
    return rec


def load_split(split):
    seq, y, acc, meta = load_val(split)
    man = json.load(open(os.path.join(ROOT, "sw", "decision", "manifests", f"{split}_manifest.json")))
    for k, v in (("seq", seq), ("y", y), ("acc", acc)):
        if asha(v) != man[f"{k}_sha256"]:
            die(f"data/decision/{split}: {k} differs from the manifest")
    return seq, acc, meta, man


# ---------------------------------------------------------------- decisions
_W = {}


def _init(q, seq, meta):
    _W.update(q=q, seq=seq, meta=meta)


def _int_decide(j):
    q, seq, meta = _W["q"], _W["seq"], _W["meta"]
    ir = IntRunner(q)
    for t in range(4 + 5 * meta[j]["t0"] + 1):
        li = ir.step(int(seq[j, t]), t)
    l4 = np.asarray(li[:4])
    return 3 - int(np.argmax(l4[::-1]))


def int8_decisions(export, seq, meta, jobs):
    import pickle
    q = pickle.load(open(os.path.join(ROOT, "build", "decision", f"{export}.qprog.pkl"), "rb"))
    with Pool(jobs, initializer=_init, initargs=(q, seq, meta)) as p:
        return np.array(p.map(_int_decide, range(len(seq)), chunksize=8))


def load_frozen_float(m):
    rec = json.load(open(os.path.join(ROOT, m["checkpoint"][:-3] + ".json")))
    net = build(rec["spec"])
    net.load_state_dict(torch.load(os.path.join(ROOT, m["checkpoint"]), map_location="cpu"))
    return net


def decisions(frozen, seq, acc, meta, int8, jobs):
    dec = dict(rule=token_policy(seq, meta, "rule"), fsm=token_policy(seq, meta, "fsm"))
    for m in frozen["learned"]:
        _, pred = eval_pairs(load_frozen_float(m), seq, acc, meta, "cpu")
        dec[m["name"]] = np.asarray(pred)
        if int8:
            t = time.time()
            dec[m["name"] + "_int8"] = int8_decisions(m["export"], seq, meta, jobs)
            print(f"  {m['export']} INT8: {time.time() - t:.0f}s", flush=True)
    return dec


def family_keys(dec, fam, int8=False):
    if fam in ("rule", "fsm"):
        return [fam]
    return sorted(k for k in dec if k.startswith(fam + "_s") and k.endswith("_int8") == int8)


# ---------------------------------------------------------------- H1
def boot_pairs(stat, npair, rng):
    idx = rng.integers(0, npair, (NBOOT, npair))
    v = np.array([stat(i) for i in idx])
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def h1(ok, fams, rng):
    base = ok["rule"]
    npair = len(base) // 2
    rows = {}
    for fam, keys in fams.items():
        per = []
        for k in keys:
            b = int((ok[k] & ~base).sum())                     # method right, rule wrong
            c = int((~ok[k] & base).sum())
            p = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0
            d = 100 * (ok[k].mean() - base.mean())             # reduction of the wrong-action rate (pp)
            o2, b2 = ok[k].reshape(-1, 2), base.reshape(-1, 2)
            ci = boot_pairs(lambda i: 100 * (o2[i].mean() - b2[i].mean()), npair, rng)
            per.append(dict(key=k, wrong_rate=float(1 - ok[k].mean()), n_method_only=b, n_rule_only=c, p=p,
                            reduction_pp=float(d), reduction_ci=ci))
        rows[fam] = dict(seeds=per, p_max=max(s["p"] for s in per), reduction_min_pp=min(s["reduction_pp"] for s in per))
    adj = holm([rows[f]["p_max"] for f in rows])
    for f, pa in zip(rows, adj):
        r = rows[f]
        r["p_holm"] = pa
        r["supported"] = bool(pa < ALPHA and r["reduction_min_pp"] >= PRACT)
    return dict(rule_wrong_rate=float(1 - base.mean()), n_scen=int(len(base)), methods=rows,
                test="exact McNemar (two-sided binomial on discordant scenarios) per seed; largest p; Holm over "
                     "the three methods; supported iff Holm p < 0.05 and the smallest seed reduction >= 5 pp")


# ---------------------------------------------------------------- H2
def pair_table(ok, meta, keys):
    out = {}
    for k in keys:
        pair = ok[k].reshape(-1, 2).all(1)
        by = {}
        for j, m in enumerate(meta[::2]):
            by.setdefault((m["template"], int(m["d"])), []).append(pair[j])
        out[k] = {f"{t}/d{d}": float(np.mean(v)) for (t, d), v in sorted(by.items())}
    return out


def logit_cluster(X, y, groups, max_iter=100, tol=1e-10):
    """Binomial GLM (logit link) by Newton-Raphson with a cluster-robust sandwich covariance, the same estimator as
    statsmodels GLM(...).fit(cov_type="cluster", cov_kwds={"groups": groups}) with its default small-sample correction
    G/(G-1) * (N-1)/(N-K); Wald z tests.  numpy only: the analysis environment's pandas/statsmodels do not import
    (numpy 2 vs. pandas 1.4 ABI), and the estimator is checked against statsmodels in tests/decision/test_h2.py."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, k = X.shape
    beta = np.zeros(k)

    def nll(b):
        eta = X @ b
        return float(np.sum(np.logaddexp(0.0, eta) - y * eta))
    f = nll(beta)
    for it in range(max_iter):
        mu = 1.0 / (1.0 + np.exp(-(X @ beta)))
        H = X.T @ (X * (mu * (1 - mu))[:, None])
        step = np.linalg.solve(H, X.T @ (y - mu))
        t = 1.0
        while nll(beta + t * step) > f + 1e-12 and t > 1e-8:
            t /= 2
        beta, f_old = beta + t * step, f
        f = nll(beta)
        if abs(f_old - f) < tol * (1 + abs(f)):
            break
    else:
        raise RuntimeError("logit did not converge")
    if np.abs(beta).max() > 30:
        raise RuntimeError("logit: (quasi-)complete separation")
    mu = 1.0 / (1.0 + np.exp(-(X @ beta)))
    Hinv = np.linalg.inv(X.T @ (X * (mu * (1 - mu))[:, None]))
    u = X * (y - mu)[:, None]                                  # score per observation
    gid = np.unique(groups, return_inverse=True)[1]
    G = gid.max() + 1
    ug = np.zeros((G, k))
    np.add.at(ug, gid, u)
    cov = Hinv @ (ug.T @ ug) @ Hinv * (G / (G - 1.0)) * ((n - 1.0) / (n - k))
    se = np.sqrt(np.diag(cov))
    z = beta / se
    return dict(params=beta, bse=se, p=2 * stats.norm.sf(np.abs(z)),
                ci=np.stack([beta - stats.norm.ppf(0.975) * se, beta + stats.norm.ppf(0.975) * se], 1),
                n_groups=int(G), iterations=it + 1)


def h2_rows(ok, meta, fams):
    rows = []
    for fam in ("gru", "lm"):
        for s, k in enumerate(fams[fam]):
            pair = ok[k].reshape(-1, 2).all(1)
            for j, m in enumerate(meta[::2]):
                if m["d"] <= 16 and m["template"] != "D4":
                    rows.append((j, int(fam == "lm"), int(m["d"]), s, int(pair[j])))
    return np.array(rows, dtype=np.int64).reshape(-1, 5)    # pair, lm, d, seed, y


H2_COLS = ["Intercept", "C(seed)[T.1]", "C(seed)[T.2]", "lm", "d", "lm:d"]


def h2_design(R):
    pair, lm, d, seed, y = R.T
    X = np.column_stack([np.ones(len(R)), seed == 1, seed == 2, lm, d, lm * d]).astype(float)
    return X, y, pair


def h2(ok, meta, fams, rng):
    R = h2_rows(ok, meta, fams)
    res = dict(n_rows=int(len(R)), n_pairs=int(len(np.unique(R[:, 0]))),
               model="logit P(pair discriminated) ~ lm + d + lm:d + C(seed); SE clustered on the pair (sandwich, "
                     "small-sample corrected); two-sided Wald z", cells={})
    for lm in (0, 1):
        for d in sorted(set(R[:, 2].tolist())):
            sel = (R[:, 1] == lm) & (R[:, 2] == d)
            res["cells"][f"{'LM' if lm else 'GRU'}/d{d}"] = float(R[sel, 4].mean())
    try:
        X, y, g = h2_design(R)
        fit = logit_cluster(X, y, g)
        i, il, idd = H2_COLS.index("lm:d"), H2_COLS.index("lm"), H2_COLS.index("d")
        res.update(interaction=float(fit["params"][i]), interaction_se=float(fit["bse"][i]),
                   interaction_ci=[float(c) for c in fit["ci"][i]], p=float(fit["p"][i]),
                   lm_main=float(fit["params"][il]), d_main=float(fit["params"][idd]))
        res["supported"] = bool(res["p"] < ALPHA and res["interaction"] > 0)
    except Exception as e:                                    # e.g. complete separation
        res.update(error=repr(e), supported=False)
    lm2, gr2 = [ok[k].reshape(-1, 2).all(1) for k in fams["lm"]], [ok[k].reshape(-1, 2).all(1) for k in fams["gru"]]
    res["gap_by_d"] = {}
    for d in sorted({int(m["d"]) for m in meta[::2]}):
        sel = np.array([m["d"] == d and m["template"] != "D4" for m in meta[::2]])
        if sel.any():
            idx = np.flatnonzero(sel)
            g = lambda i: 100 * (np.mean([x[idx[i]].mean() for x in lm2]) - np.mean([x[idx[i]].mean() for x in gr2]))
            res["gap_by_d"][f"d{d}"] = dict(lm_minus_gru_pp=float(g(np.arange(len(idx)))),
                                            ci=boot_pairs(g, len(idx), rng), in_window=d <= 16)
    return res


# ---------------------------------------------------------------- closed loop
def closed_loop(frozen, split, n):
    cl_split = "val_cl" if split == "val" else "test_cl"
    P, bank, cls = CL.cl_scenarios(cl_split, n)
    B = len(cls)
    summ, em = {}, {}
    t = time.time()
    for name, pol in (("rule", RulePolicy(B)), ("fsm", FSMPolicy(B))):
        summ[name], em[name], _ = CL.run_policy(pol, P, bank, cls)
    for m in frozen["learned"]:
        summ[m["name"]], em[m["name"]], _ = CL.run_policy(CL.TorchPolicy(load_frozen_float(m), B), P, bank, cls)
        print(f"  closed loop {m['name']}: {time.time() - t:.0f}s", flush=True)
    return dict(split=cl_split, n=B, steps=CL.N_STEPS, params_sha256=CL.params_sha(P), metric_version=CL.METRIC_VERSION,
                summary=summ), em, np.asarray(cls)


def recovery_tests(em, fams):
    def fam_rec(f):
        ks = fams[f]
        has = np.all([em[k]["has_req"] for k in ks], axis=0)
        return np.mean([np.where(em[k]["has_req"], em[k]["recovery"], 0) for k in ks], axis=0), has
    out = []
    for a_, b_ in (("fsm", "rule"), ("gru", "rule"), ("lm", "rule"), ("lm", "gru")):
        ra, ha = fam_rec(a_)
        rb, hb = fam_rec(b_)
        m = ha & hb
        x, y = ra[m], rb[m]
        if (x != y).any():
            w = stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
            p = float(w.pvalue)
        else:
            p = 1.0
        out.append(dict(a=a_, b=b_, n=int(m.sum()), median_a=float(np.median(x)), median_b=float(np.median(y)),
                        mean_diff=float((x - y).mean()), p=p))
    for r, pa in zip(out, holm([r["p"] for r in out])):
        r["p_holm"] = pa
    return dict(test="Wilcoxon signed-rank, two-sided, episodes with a requirement under both methods; recovery "
                     "censored at the episode end; learned families averaged over seeds; Holm over 4", pairs=out)


def rate_cis(em, fams, rng):
    out = {}
    for f, ks in fams.items():
        for metric in ("missed", "violation"):
            v = np.mean([em[k][metric] for k in ks], axis=0).astype(float)
            idx = rng.integers(0, len(v), (NBOOT, len(v)))
            out[f"{f}/{metric}"] = dict(rate=float(v.mean()), ci=[float(np.quantile(v[idx].mean(1), q)) for q in (0.025, 0.975)])
    return out


# ---------------------------------------------------------------- H3
def read_cycles(path, col):
    if not os.path.exists(path):
        return None
    a = np.loadtxt(path, dtype=np.int64, ndmin=2)
    return a[:, col] if len(a) else None


def h3(lm, gru):
    ns, st = BOARD
    res = dict(test="Mann-Whitney U (location) and Brown-Forsythe (spread), RTL vs soft-core b1 (timer interrupt on), "
                    "two-sided, Holm over all H3 tests; b2 (interrupt off) reported", policies={})
    tests = []
    for pol, model in (("rule", lm), ("fsm", lm), ("gru", gru), ("lm", lm)):
        rtl = read_cycles(os.path.join(ROOT, "build", "decision", "cycles", f"{model}_{pol}_{ns}x{st}.txt"), 2)
        # MicroBlaze V measurements (scripts/mbv/xsdb_mbv_run.tcl, copied to model/decision/mbv/<cfg>/) when
        # present, else the PicoRV32 proxy (b1 = timer interrupt on, b2 = off)
        mb1 = read_cycles(os.path.join(ROOT, "model", "decision", "mbv", "b1", f"{pol}_cycles.txt"), 2)
        mb2 = read_cycles(os.path.join(ROOT, "model", "decision", "mbv", "b2", f"{pol}_cycles.txt"), 2)
        tag = f"{pol}_irq" if pol in ("rule", "fsm") else f"{pol}_{model}_irq"
        b1 = mb1 if mb1 is not None else read_cycles(os.path.join(ROOT, "build", "softcore", tag + "1", "cycles.txt"), 2)
        b2 = mb2 if mb2 is not None else read_cycles(os.path.join(ROOT, "build", "softcore", tag + "0", "cycles.txt"), 2)
        if rtl is None or b1 is None:
            res["policies"][pol] = dict(missing=True)
            continue

        def d(x):
            return dict(n=int(len(x)), median=float(np.median(x)), max=int(x.max()), min=int(x.min()),
                        iqr=float(np.subtract(*np.quantile(x, [0.75, 0.25]))), sd=float(x.std(ddof=1)) if len(x) > 1 else 0.0)
        r = dict(rtl=d(rtl), b1=d(b1), b2=d(b2) if b2 is not None else None,
                 baseline="MicroBlaze V" if mb1 is not None else "PicoRV32 proxy")
        mw = stats.mannwhitneyu(rtl, b1, alternative="two-sided")
        bf = stats.levene(rtl, b1, center="median")
        r["mw_p"], r["bf_p"] = float(mw.pvalue), float(bf.pvalue) if np.isfinite(bf.pvalue) else 1.0
        r["worst_ratio_b1"] = round(float(b1.max()) / float(rtl.max()), 1)
        res["policies"][pol] = r
        tests += [(pol, "mw_p"), (pol, "bf_p")]
    adj = holm([res["policies"][p][k] for p, k in tests]) if tests else []
    for (p, k), pa in zip(tests, adj):
        res["policies"][p][k + "_holm"] = pa
    for p, r in res["policies"].items():
        if r.get("missing"):
            continue
        lat = r["mw_p_holm"] < ALPHA and r["rtl"]["median"] < r["b1"]["median"] and r["rtl"]["max"] < r["b1"]["max"]
        jit = r["bf_p_holm"] < ALPHA and r["rtl"]["iqr"] <= r["b1"]["iqr"] and r["rtl"]["sd"] < r["b1"]["sd"]
        r["supported_latency"], r["supported_jitter"] = bool(lat), bool(jit)
    return res


# ---------------------------------------------------------------- reports
def f3(x):
    return f"{x:.3f}"


def pv(p):
    return "< 0,001" if p < 1e-3 else f"{p:.3f}".replace(".", ",")


def write_d53(out, res):
    s = res
    L = [f"# D5.3 İstatistik ve hata analizi ({s['split']})", "",
         f"*Üreten: `sw/decision/final_eval.py --split {s['split']}`; {s['created']}; git {s['git'][:7] if s['git'] else '–'}"
         f"{' (kirli ağaç)' if s.get('dirty') else ''}. Donmuş küme `model/decision/frozen_v1/policies_v1.json` "
         f"(sha256 {s['policies_v1_sha256'][:12]}…), bütün hash'ler doğrulandı.*", ""]
    if s["split"] == "val":
        L += ["**Kuru çalıştırma.** Doğrulama bölümünde model seçimi yapıldığı için buradaki p değerleri ön kayıtlı "
              "testin sonucu değildir; amaç düzeneği uçtan uca denemektir. Ön kayıtlı testler test bölümünde bir kez "
              "yapılır.", ""]
    h = s["H1"]
    L += ["## H1: geçmişi gören yöntemler eşik kuralından daha az yanlış eylem seçer", "",
          f"Kural yanlış eylem oranı {f3(h['rule_wrong_rate'])} ({h['n_scen']} senaryo). {h['test']}.", "",
          "| Yöntem | Tohum | Yanlış eylem | Azalma (yp) | %95 GA | yalnız yöntem doğru | yalnız kural doğru | p |",
          "|---|---|---|---|---|---|---|---|"]
    for f, r in h["methods"].items():
        for x in r["seeds"]:
            L.append(f"| {f.upper()} | {x['key']} | {f3(x['wrong_rate'])} | {x['reduction_pp']:+.1f} | "
                     f"[{x['reduction_ci'][0]:+.1f}, {x['reduction_ci'][1]:+.1f}] | {x['n_method_only']} | "
                     f"{x['n_rule_only']} | {pv(x['p'])} |")
    L += ["", "| Yöntem | en büyük p | Holm p | en küçük azalma (yp) | Karar |", "|---|---|---|---|---|"]
    for f, r in h["methods"].items():
        L.append(f"| {f.upper()} | {pv(r['p_max'])} | {pv(r['p_holm'])} | {r['reduction_min_pp']:+.1f} | "
                 f"{'destekleniyor' if r['supported'] else 'desteklenmiyor'} |")
    h = s["H2"]
    L += ["", "## H2: pencere içinde uzaklık arttıkça LM − GRU ayırt etme farkı LM lehine artar", "",
          f"{h['model']}. {h['n_pairs']} çift × 2 yöntem × 3 tohum = {h['n_rows']} satır (d ≤ 16, D4 hariç).", ""]
    if "error" in h:
        L.append(f"Model kurulamadı: `{h['error']}`.")
    else:
        L.append(f"Etkileşim (lm:d) {h['interaction']:+.4f} (SE {h['interaction_se']:.4f}, %95 GA "
                 f"[{h['interaction_ci'][0]:+.4f}, {h['interaction_ci'][1]:+.4f}]), p = {pv(h['p'])} → "
                 f"**{'destekleniyor' if h['supported'] else 'desteklenmiyor'}**.")
    L += ["", "| d | LM − GRU (yp, tohum ortalaması) | %95 GA | pencere |", "|---|---|---|---|"]
    for d, g in h["gap_by_d"].items():
        L.append(f"| {d[1:]} | {g['lm_minus_gru_pp']:+.1f} | [{g['ci'][0]:+.1f}, {g['ci'][1]:+.1f}] | "
                 f"{'içinde' if g['in_window'] else 'dışında (negatif kontrol)'} |")
    c = s["closed_loop"]
    L += ["", f"## Kapalı döngü ({c['split']}, {c['n']} bölüm × {c['steps']} adım)", "",
          "| Yöntem | kaçırılan arıza | %95 GA | ham öneri ihlali | %95 GA |", "|---|---|---|---|---|"]
    for f in ("rule", "fsm", "gru", "lm"):
        m, v = c["rates"].get(f"{f}/missed"), c["rates"].get(f"{f}/violation")
        if m:
            L.append(f"| {f.upper()} | {f3(m['rate'])} | [{f3(m['ci'][0])}, {f3(m['ci'][1])}] | {f3(v['rate'])} | "
                     f"[{f3(v['ci'][0])}, {f3(v['ci'][1])}] |")
    L += ["", f"Toparlanma süresi: {c['recovery']['test']}.", "",
          "| Karşılaştırma | n | medyan (adım) | ort. fark | p | Holm p |", "|---|---|---|---|---|---|"]
    for r in c["recovery"]["pairs"]:
        L.append(f"| {r['a'].upper()} – {r['b'].upper()} | {r['n']} | {r['median_a']:.1f} / {r['median_b']:.1f} | "
                 f"{r['mean_diff']:+.2f} | {pv(r['p'])} | {pv(r['p_holm'])} |")
    h = s["H3"]
    L += ["", "## H3: RTL, yumuşak çekirdeğe göre daha düşük en kötü durum gecikmesi ve titreşim", "",
          f"{h['test']}. Taban: " + ", ".join(f"{p.upper()} {r.get('baseline', '–')}" for p, r in h["policies"].items())
          + " (PicoRV32 vekili önbelleksizdir; MicroBlaze V ölçümleri `model/decision/mbv/` altına gelince onlar kullanılır).", "",
          "| Politika | RTL medyan / maks | b1 medyan / maks | b2 maks | en kötü oran | MW Holm p | BF Holm p | gecikme | titreşim |",
          "|---|---|---|---|---|---|---|---|---|"]
    for p, r in h["policies"].items():
        if r.get("missing"):
            L.append(f"| {p.upper()} | – | – | – | – | – | – | ölçüm yok | ölçüm yok |")
            continue
        L.append(f"| {p.upper()} | {r['rtl']['median']:,.0f} / {r['rtl']['max']:,} | {r['b1']['median']:,.0f} / "
                 f"{r['b1']['max']:,} | {r['b2']['max']:,} | {r['worst_ratio_b1']}× | {pv(r['mw_p_holm'])} | "
                 f"{pv(r['bf_p_holm'])} | {'destekleniyor' if r['supported_latency'] else 'desteklenmiyor'} | "
                 f"{'destekleniyor' if r['supported_jitter'] else 'desteklenmiyor'} |".replace(",", "."))
    L += ["", "## Hata analizi: hücre başına çift doğruluğu (tohum ortalaması)", ""]
    cells = s["cells"]
    keys = sorted(next(iter(cells.values())).keys())
    L += ["| Hücre | " + " | ".join(m.upper() for m in cells) + " |", "|---" * (len(cells) + 1) + "|"]
    for k in keys:
        L.append(f"| {k} | " + " | ".join(f3(cells[m][k]) for m in cells) + " |")
    if s.get("int8"):
        L += ["", "## INT8 (donanımdaki kararlar)", "", "| Model | float çift doğruluğu | INT8 çift doğruluğu | karar uyuşması |",
              "|---|---|---|---|"]
        for k, v in s["int8"].items():
            L.append(f"| {k} | {f3(v['float_pair'])} | {f3(v['int8_pair'])} | {f3(v['agree'])} |")
    open(os.path.join(out, "D5.3_istatistik.md"), "w").write("\n".join(L) + "\n")


def write_d54(out, res):
    hw = json.load(open(os.path.join(ROOT, "model", "decision", "hw_report.json"))) \
        if os.path.exists(os.path.join(ROOT, "model", "decision", "hw_report.json")) else {}
    rows = {r["config"]: r for r in hw.get("rows", [])}
    L = [f"# D5.4 Kalite, donanım, gecikme karşılaştırması ({res['split']})", "",
         "*Üreten: `sw/decision/final_eval.py`; kalite bu koşudan, donanım `model/decision/hw_report.json` (D4.7), "
         "yumuşak çekirdek `model/decision/softcore.json`.*", "",
         "| Yöntem | çift doğruluğu (ort.) | yanlış eylem | kaçırılan arıza (kapalı döngü) | LUT | FF | RAMB36 | Fmax (MHz) | "
         "en kötü karar (µs, 25 MHz) | yumuşak çekirdek b1 en kötü (ms, 25 MHz) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for f in ("rule", "fsm", "gru", "lm"):
        q = res["quality"][f]
        r = next((v for k, v in rows.items() if k.lower().startswith(f) and "açık" in k), {})
        h3 = res["H3"]["policies"].get(f, {})
        soft = f"{h3['b1']['max'] / 25000:.2f}" if h3.get("b1") else "–"
        L.append(f"| {f.upper()} | {f3(q['pair'])} | {f3(q['wrong'])} | {f3(res['closed_loop']['rates'][f + '/missed']['rate'])} | "
                 f"{r.get('lut', '–')} | {r.get('ff', '–')} | {r.get('ramb36', '–')} | {r.get('fmax_mhz', '–')} | "
                 f"{r.get('latency_us_25', '–')} | {soft} |")
    L += ["", "Enerji: açık kaynak akışta güç modeli yok; Vivado `report_power` sonuçları (Windows betikleri) gelince "
          "eklenecek. Yaşam döngüsü maliyeti: parametre sayısı ve eğitim süresi `D5.3` ile `model/decision/frozen_v1/` "
          "kayıtlarında.", ""]
    open(os.path.join(out, "D5.4_karsilastirma.md"), "w").write("\n".join(L))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("val", "test"), required=True)
    ap.add_argument("--confirm-open-test", action="store_true")
    ap.add_argument("--n-cl", type=int, default=1200, help="closed-loop episodes (D1.5: 1200)")
    ap.add_argument("--no-int8", action="store_true", help="skip the INT8 (hardware) decisions")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    if a.split == "val" and a.confirm_open_test:
        die("--confirm-open-test is only for --split test")
    frozen = verify_frozen()                                       # before any data is read
    stamp = open_test_guard(a) if a.split == "test" else None
    lm = next(m["export"] for m in frozen["learned"] if m["name"] == "lm_s0")
    gru = next(m["export"] for m in frozen["learned"] if m["name"] == "gru_s0")
    out = os.path.join(ROOT, "docs", "decision", "sonuclar", f"final_{a.split}")
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(20261217)
    t0 = time.time()
    seq, acc, meta, man = load_split(a.split)
    print(f"{a.split}: {len(seq)} scenarios, hashes match the manifest", flush=True)
    dec = decisions(frozen, seq, acc, meta, not a.no_int8, a.jobs)
    n = len(seq)
    ok = {k: acc[np.arange(n), v].astype(bool) for k, v in dec.items()}
    fams = {f: family_keys(dec, f) for f in ("rule", "fsm", "gru", "lm")}
    res = dict(split=a.split, created=time.strftime("%Y-%m-%d %H:%M"), git=git_rev(),
               dirty=bool(subprocess.check_output(["git", "status", "--porcelain", "-uno"], cwd=ROOT, text=True).strip()),
               policies_v1_sha256=sha(os.path.join("model", "decision", "frozen_v1", "policies_v1.json")),
               manifest=dict(seq_sha256=man["seq_sha256"], n_pairs=man["n_pairs"]), test_opening=stamp)
    res["H1"] = h1(ok, {f: fams[f] for f in ("fsm", "gru", "lm")}, rng)
    res["H2"] = h2(ok, meta, fams, rng)
    pt = pair_table(ok, meta, [k for ks in fams.values() for k in ks])
    res["cells"] = {f: {c: float(np.mean([pt[k][c] for k in fams[f]])) for c in pt[fams[f][0]]} for f in fams}
    res["quality"] = {f: dict(pair=float(np.mean([ok[k].reshape(-1, 2).all(1).mean() for k in fams[f]])),
                              wrong=float(np.mean([1 - ok[k].mean() for k in fams[f]]))) for f in fams}
    if not a.no_int8:
        res["int8"] = {k: dict(float_pair=float(ok[k].reshape(-1, 2).all(1).mean()),
                               int8_pair=float(ok[k + "_int8"].reshape(-1, 2).all(1).mean()),
                               agree=float((dec[k] == dec[k + "_int8"]).mean()))
                       for f in ("gru", "lm") for k in fams[f]}
    print(f"open loop: {time.time() - t0:.0f}s", flush=True)
    cl, em, cls = closed_loop(frozen, a.split, a.n_cl)
    cl["recovery"] = recovery_tests(em, fams)
    cl["rates"] = rate_cis(em, fams, rng)
    res["closed_loop"] = cl
    res["H3"] = h3(lm, gru)
    arrays = {f"dec_{k}": v.astype(np.int8) for k, v in dec.items()}
    arrays.update({f"ok_{k}": v for k, v in ok.items()})
    arrays["template"] = np.array([m["template"] for m in meta])
    arrays["d"] = np.array([m["d"] for m in meta], dtype=np.int16)
    arrays["cl_class"] = cls
    for k, e in em.items():
        for mk in ("G", "K", "K_miss", "T", "R", "S", "violation", "missed", "recovery", "censored", "has_req"):
            arrays[f"cl_{k}_{mk}"] = np.asarray(e[mk])
    npz = os.path.join(out, "D5.2_traces.npz")
    np.savez_compressed(npz, **arrays)
    json.dump(dict(file=os.path.relpath(npz, ROOT), sha256=sha(os.path.relpath(npz, ROOT)), arrays=sorted(arrays),
                   split=a.split, n_scenarios=n, closed_loop_episodes=cl["n"]),
              open(os.path.join(out, "D5.2_traces.json"), "w"), indent=1)
    json.dump(res, open(os.path.join(out, "D5.3_istatistik.json"), "w"), indent=1)
    write_d53(out, res)
    write_d54(out, res)
    print(f"done {time.time() - t0:.0f}s -> {os.path.relpath(out, ROOT)}", flush=True)


if __name__ == "__main__":
    main()
