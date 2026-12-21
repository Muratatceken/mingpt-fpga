"""Deftere yazılacak örnek: tek bir kararın baştan sona sayıları (lm_s0, INT8, FPGA motoru).

    <anaconda python> report/defter/defter.py [--rtl]        (make defter bunu çağırır)

Bir doğrulama çiftini (el kitabının attention haritasındaki çift: BAT_SEN, d = 8) token token koşturur.
Her token için motorun 31 komutunu sw/zoo/quant.py:IntRunner ile aynı tamsayı aritmetiğiyle yürütür, karar
tokenında (MODE, konum 239) her komutun girdisini ve çıktısını kaydeder ve her tokenda 64 logitin IntRunner ile
bit bit aynı olduğunu assert eder.  --rtl: aynı iki diziyi C yorumlayıcısı (sw/c/zoo_run.c) ve RTL
(rtl/zoo/zoo_core.sv, Verilator) ile de koşturur; sonuç gen/rtl.json.
Çıktı: report/defter/gen/{sayilar.tex, tab_*.tex}.  Yalnız doğrulama bölümü kullanılır (test kapalı).
"""
import json
import math
import os
import pickle
import re
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "sw", "decision"))
sys.path.insert(0, os.path.join(ROOT, "sw", "zoo"))
import guard  # noqa: E402
import perf_model  # noqa: E402
from contract import ACTIONS, C as CONTRACT, EDGES, MODEL, MODES, tok_names  # noqa: E402
from models_dec import SPECS, build  # noqa: E402
from models import rope_interleaved, split_heads  # noqa: E402
from quant import ATT_RS, EXP_LUT, ROPE_F, IntRunner, norm_int, requant, rope_int, sat  # noqa: E402
from train_policy import load_val  # noqa: E402

GEN = os.path.join(HERE, "gen")
NAMES = tok_names()
MACROS = {}
DECK = {}          # ham sayılar -> gen/defter.json (sunum betiği okur)


# ----------------------------------------------------------------------------- biçim
def thou(v):
    s = f"{int(v):,}".replace(",", "\\,")
    return s.replace("-", "-")


def num(v, d=2):
    return f"{v:.{d}f}".replace(".", "{,}")


def macro(k, v):
    assert re.fullmatch(r"[A-Za-z]+", k), k
    MACROS[k] = str(v)


def write(name, text):
    with open(os.path.join(GEN, name + ".tex"), "w") as f:
        f.write(text.rstrip() + "\n")


def tt(s):
    return "\\texttt{" + str(s).replace("_", "\\_") + "}"


def tokname(i):
    return NAMES[int(i)]


def bin_range(name):
    """V9 -> '7\\,100–7\\,199 mV' (bin = kaç kenar <= kod)."""
    m = re.fullmatch(r"([VIT])(\d+)", name)
    if not m:
        return ""
    ch, b = m[1], int(m[2])
    e = EDGES[ch]
    if ch == "T":                                  # 0,1 °C birimi
        if b == 0:
            return f"$<{num(e[0] / 10, 0)}$ °C"
        if b == len(e):
            return f"$\\ge{num(e[-1] / 10, 0)}$ °C"
        return f"${num(e[b - 1] / 10, 0)}$–${num(e[b] / 10, 0)}$ °C"
    unit = {"V": "mV", "I": "mA"}[ch]
    if b == 0:
        return f"$<{thou(e[0])}$ {unit}"
    if b == len(e):
        return f"$\\ge{thou(e[-1])}$ {unit}"
    return f"${thou(e[b - 1])}$–${thou(e[b] - 1)}$ {unit}"


def tokdesc(i):
    n = tokname(i)
    if n.startswith("ACT_"):
        return "uygulanan eylem: " + n[4:].replace("_", "\\_")
    if n.startswith("MODE_"):
        return "karar öncesi mod: " + n[5:]
    if n == "BOS":
        return "dizinin başı"
    if n.endswith("_INV"):
        return "geçersiz ölçüm"
    ch = {"V": "batarya gerilimi", "I": "yük akımı", "T": "batarya sıcaklığı"}[n[0]]
    return f"{ch} {bin_range(n)}"


# ----------------------------------------------------------------------------- izli tamsayı yürütücü
def attn_trace(q, K, Vc, o, pos0):
    """quant.attn_int ile aynı hesap; kafa başına bütün ara değerler."""
    nh, nkv, dh = o["nh"], o["nkv"], o["dh"]
    rep, Fx, CEXP = nh // nkv, o["FEXP"], o["CEXP"]
    y = np.zeros(nh * dh, dtype=np.int64)
    heads = []
    for h in range(nh):
        kv = h // rep
        qh = q[h * dh:(h + 1) * dh]
        Kh, Vh = K[:, kv * dh:(kv + 1) * dh], Vc[:, kv * dh:(kv + 1) * dh]
        s = Kh @ qh
        m = s.max()
        u = (m - s) * CEXP
        n_ = u >> Fx
        kk = (u >> (Fx - 8)) & 0xFF
        e = np.where(n_ > 15, 0, EXP_LUT[kk] >> np.minimum(n_, 15))
        E = int(e.sum())
        R = (1 << ATT_RS) // E
        A = e @ Vh
        yh = sat((A * R + (1 << (ATT_RS - 1))) >> ATT_RS, 8)
        y[h * dh:(h + 1) * dh] = yh
        heads.append(dict(kv=kv, q=qh.copy(), K=Kh.copy(), V=Vh.copy(), s=s, m=int(m), u=u, n=n_, k=kk, e=e, E=E,
                          R=R, A=A, y=yh.copy(), pos=np.arange(pos0, pos0 + len(s))))
    return y, heads


class Tracer:
    """IntRunner.step'in LM komutları (EMB16, NORM, GEMV, ROPE, KVSTORE, ATTN, MUL) için kayıtlı kopyası."""

    def __init__(self, q):
        self.q = q
        self.K, self.Vc = {}, {}

    def step(self, tok, t, record=False):
        q = self.q
        buf, rec = {}, []
        for i, o in enumerate(q.ops):
            op = o["op"]
            r = dict(i=i, op=op, o=o)
            if op == "EMB16":
                buf["R"] = q.tab[o["tok"]][tok].copy()
                r.update(out=buf["R"].copy())
            elif op == "NORM":
                x = buf[o["src"]]
                seg = [int(v) for v in x]
                Q = sum(v * v for v in seg) + o["E"]
                k = max(0, (40 - Q.bit_length()) // 2)
                rt = math.isqrt(Q << (2 * k))
                inv = (o["K"] << k) // rt
                buf[o["dst"]] = norm_int(x, o)
                r.update(inp=x.copy(), Q=Q, k=k, rt=rt, inv=inv, out=buf[o["dst"]].copy())
            elif op == "GEMV":
                L = q.lin[o["lin"]]
                x = np.concatenate([buf[s] for s in o["srcs"]]).astype(np.int64)
                acc = L["W"] @ x + L["b"]
                mode = o["mode"]
                r.update(inp=x.copy(), acc=acc.copy(), W=L["W"], m0=L["m0"], sh=L["sh"], b=L["b"])
                if mode == "o8":
                    buf[o["dst"]] = requant(acc, L["m0"], L["sh"], 8)
                    r.update(out=buf[o["dst"]].copy())
                elif mode == "radd":
                    add = requant(acc, L["m0"], L["sh"], 16)
                    r.update(before=buf["R"].copy(), add=add.copy())
                    buf["R"] = sat(buf["R"] + add, 16)
                    r.update(out=buf["R"].copy())
                elif mode == "lut":
                    pre = requant(acc, L["m0"], L["sh"], 8)
                    buf[o["dst"]] = q.lut[i][pre + 128]
                    r.update(pre=pre.copy(), out=buf[o["dst"]].copy())
                elif mode == "logit":
                    buf["L"] = requant(acc, L["m0"], L["sh"], 16)
                    r.update(out=buf["L"].copy())
            elif op == "ROPE":
                nr = len(q.rope[0])
                c, s = q.rope[0][t % nr], q.rope[1][t % nr]
                r.update(inp=buf[o["buf"]].copy(), c=c, s=s)
                buf[o["buf"]] = rope_int(buf[o["buf"]], o["nh"], o["dh"], o["style"], c, s)
                r.update(out=buf[o["buf"]].copy())
            elif op == "KVSTORE":
                l = o["layer"]
                self.K.setdefault(l, []).append(buf[o["k"]].copy())
                self.Vc.setdefault(l, []).append(buf[o["v"]].copy())
                r.update(k=buf[o["k"]].copy(), v=buf[o["v"]].copy())
            elif op == "ATTN":
                l = o["layer"]
                K, Vc = np.array(self.K[l]), np.array(self.Vc[l])
                if o.get("win"):
                    K, Vc = K[-o["win"]:], Vc[-o["win"]:]
                y, heads = attn_trace(buf[o["q"]], K, Vc, o, t - len(K) + 1)
                buf[o["dst"]] = y
                r.update(out=y.copy(), heads=heads)
            elif op == "MUL":
                a, b = buf[o["a"]], buf[o["b"]]
                buf[o["dst"]] = requant(a * b, o["m0"], o["sh"], 8)
                r.update(a=a.copy(), b=b.copy(), out=buf[o["dst"]].copy())
            else:
                raise ValueError(op)
            if record:
                rec.append(r)
        return buf["L"], rec


def run_int(q, toks):
    ref, tr = IntRunner(q), Tracer(q)
    logits, rec = [], None
    for t, tk in enumerate(toks):
        a = np.asarray(ref.step(int(tk), t))
        b, r = tr.step(int(tk), t, record=(t == len(toks) - 1))
        assert np.array_equal(a, b), t
        logits.append(b)
        if r:
            rec = r
    return np.array(logits), rec


# ----------------------------------------------------------------------------- float model (karşılaştırma)
def float_forward(mdl, idx):
    L = idx.shape[1]
    pos = torch.arange(L) % mdl.cos.shape[0]
    c, s = mdl.cos[pos], mdl.sin[pos]
    x = mdl.tok_embeddings(idx)
    atts = []
    for b in mdl.layers:
        a = b["attention_norm"](x)
        qv = rope_interleaved(split_heads(b["wq"](a), mdl.n_head), c, s)
        k = rope_interleaved(split_heads(b["wk"](a), mdl.n_kv), c, s)
        v = split_heads(b["wv"](a), mdl.n_kv)
        rep = mdl.n_head // mdl.n_kv
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        att = (qv @ k.transpose(-2, -1)) / math.sqrt(qv.size(-1))
        i = torch.arange(L)
        rel = i[:, None] - i[None, :]
        att = att.masked_fill(~((rel >= 0) & (rel < mdl.W)), float("-inf"))
        pr = F.softmax(att, -1)
        atts.append(pr)
        y = (pr @ v).transpose(1, 2).contiguous().view(1, L, -1)
        x = x + b["wo"](y)
        f = b["ffn_norm"](x)
        x = x + b["w2"](F.silu(b["w1"](f)) * b["w3"](f))
    return mdl.output(mdl.norm(x)), atts


def decide(l4):
    return 3 - int(np.argmax(np.asarray(l4)[::-1]))


# ----------------------------------------------------------------------------- RTL ve C
def run_rtl(q, seqs):
    out = os.path.join(ROOT, "build", "defter")
    os.makedirs(out, exist_ok=True)
    tv = os.path.join(out, "tv.txt")
    with open(tv, "w") as f:
        f.write(f"{len(seqs)} {q.V}\n")
        for toks in seqs:
            ir = IntRunner(q)
            f.write(f"{len(toks)}\n")
            for t, tk in enumerate(toks):
                lg = np.asarray(ir.step(int(tk), t)).astype(np.int64)
                f.write(f"{int(tk)} " + " ".join(str(int(x)) for x in lg) + "\n")
    env = dict(os.environ, PATH="/opt/homebrew/bin:" + os.environ.get("PATH", ""))
    xsdk = subprocess.run(["xcode-select", "-p"], capture_output=True, text=True).stdout.strip()
    if xsdk and sys.platform == "darwin":
        env.setdefault("SDKROOT", f"{xsdk}/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk")
    cbin = os.path.join(out, "zoo_run")
    subprocess.run(["cc", "-O2", "-std=c99", "-o", cbin, "sw/c/zoo_run.c"], cwd=ROOT, check=True, env=env)

    def result(cmd, e):
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=e)
        line = next((ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")), None)
        assert line, (cmd, r.stdout[-1500:], r.stderr[-1500:])
        return {k: int(v) for k, v in re.findall(r"(\w+) (-?\d+)(?!\.)", line)}

    res = dict(c=result([cbin, "mem/decision/lm_s0", "--tv", tv, "--reps", "1"], env),
               rtl=result(["scripts/zoo_sim.sh", "mem/decision/lm_s0", str(len(seqs)), "spec"], dict(env, TV=tv)),
               tokens=int(sum(len(s) for s in seqs)))
    json.dump(res, open(os.path.join(GEN, "rtl.json"), "w"), indent=1)
    return res


# ----------------------------------------------------------------------------- FPGA kaynakları (netlist)
def memory_map():
    f = os.path.join(ROOT, "build", "decision", "netlist", "lm_s0_lm", "netlist.v")
    s = open(f).read()
    bram = {}
    for typ, name in re.findall(r"(RAMB(?:18|36)E1) #\(.*?\)\s*(\S+)\s*\(", s, flags=re.S):
        base = re.sub(r"\.\d+\.\d+$", "", name.strip("\\")).split(".")[-1]
        if base == "mem":
            base = re.sub(r"\.\d+\.\d+$", "", name.strip("\\")).split(".")[-2]
        bram.setdefault(base, {}).setdefault(typ, 0)
        bram[base][typ] += 1
    lut = {}
    for typ, name in re.findall(r"^\s*(RAM(?:32|64)M)\s+(?:#\(.*?\)\s*)?(\S+)\s*\(", s, flags=re.M | re.S):
        base = re.sub(r"(\.\d+)+$|_\d+$", "", name.strip("\\")).split(".")[-1]
        lut[base] = lut.get(base, 0) + 1
    return bram, lut


# ----------------------------------------------------------------------------- ana
def main():
    os.makedirs(GEN, exist_ok=True)
    q = pickle.load(open(os.path.join(ROOT, "build", "decision", "lm_s0.qprog.pkl"), "rb"))
    rec = json.load(open(os.path.join(ROOT, "model", "decision", "frozen_v1", "lm_s0.json")))
    mdl = build(rec["spec"])
    mdl.load_state_dict(torch.load(os.path.join(ROOT, "model", "decision", "frozen_v1", "lm_s0.pt"),
                                   map_location="cpu"))
    mdl.eval()
    seq, y, acc, meta = load_val("val")
    t0 = meta[0]["t0"]
    pos = 4 + 5 * t0
    # el kitabındaki çift: BAT_SEN, d = 8, iki üye de (float modelde) doğru, ilk uygun çift
    chosen = None
    for j in range(0, len(seq), 2):
        if meta[j]["template"] == "BAT_SEN" and meta[j]["d"] == 8:
            ok = True
            for jj in (j, j + 1):
                with torch.no_grad():
                    lg, _ = float_forward(mdl, torch.from_numpy(seq[jj:jj + 1, :pos + 1]).long())
                ok &= bool(acc[jj, decide(lg[0, pos, :4].numpy())])
            if ok:
                chosen = j
                break
    assert chosen is not None
    ja, jb = chosen, chosen + 1
    macro("pairIndex", chosen // 2)
    macro("tZero", t0)
    macro("decPos", pos)
    macro("dVal", meta[ja]["d"])
    macro("diffStep", t0 - meta[ja]["d"])
    macro("nTok", pos + 1)
    macro("valPairs", len(seq) // 2)

    toksA, toksB = seq[ja, :pos + 1], seq[jb, :pos + 1]
    LA, recA = run_int(q, toksA)
    LB, recB = run_int(q, toksB)
    main_rec, main_toks, other_toks = recB, toksB, toksA
    macro("decTok", tt(tokname(main_toks[-1])))

    # ---------------- RTL / C (isteğe bağlı, sonuç önbellekte)
    if "--rtl" in sys.argv:
        run_rtl(q, [toksA, toksB])
    rp = os.path.join(GEN, "rtl.json")
    if os.path.exists(rp):
        rr = json.load(open(rp))
        assert rr["c"]["errors"] == 0 and rr["rtl"]["errors"] == 0 and rr["rtl"]["steps"] == rr["tokens"]
        macro("rtlTokens", thou(rr["tokens"]))
        macro("rtlLogits", thou(rr["tokens"] * q.V))
        macro("rtlErrors", rr["rtl"]["errors"])
        macro("rtlCycMin", thou(rr["rtl"]["min_cycles"]))
        macro("rtlCycMax", thou(rr["rtl"]["max_cycles"]))
    else:
        for k in ("rtlTokens", "rtlLogits", "rtlErrors", "rtlCycMin", "rtlCycMax"):
            macro(k, "?")

    # ---------------- tokenlar: karar adımı ve önceki iki adım (B), farklı adım (A ve B)
    def step_rows(toks, k, mark=None):
        rows = []
        for p in range(1 + 5 * k, min(6 + 5 * k, len(toks))):
            rows.append(f"{p} & {k} & {tt(tokname(toks[p]))} & {int(toks[p])} & {tokdesc(toks[p])} \\\\")
        return rows

    lines = []
    for k in (t0 - 2, t0 - 1, t0):
        lines += step_rows(main_toks, k)
        if k != t0:
            lines.append("\\midrule")
    write("tab_tokens", "\n".join(lines))
    ks = ks0 = t0 - meta[ja]["d"]
    lines = []
    for p in range(1 + 5 * ks, 6 + 5 * ks):
        a, b = int(toksA[p]), int(toksB[p])
        mk = "" if a == b else " $\\leftarrow$"
        lines.append(f"{p} & {tt(tokname(a))} & {tt(tokname(b))}{mk} & {tokdesc(b) if a == b else tokdesc(a) + ' / ' + tokdesc(b)} \\\\")
    write("tab_diffstep", "\n".join(lines))
    same = sum(1 for p in range(len(toksA)) if toksA[p] == toksB[p] and p > 5 * ks + 5)
    macro("sameTail", pos - (5 + 5 * ks))
    assert all(toksA[p] == toksB[p] for p in range(6 + 5 * ks, pos + 1)) and same == pos - (5 + 5 * ks)
    differ = [p for p in range(pos + 1) if toksA[p] != toksB[p]]
    macro("firstDiffPos", differ[0])
    macro("lastDiffPos", differ[-1])
    macro("nDiffTok", len(differ))
    # BAT_SEN şablonu (sw/decision/pairs.py): A takılı gerilim sensörü, B batarya kapasite kaybı
    assert meta[ja]["template"] == "BAT_SEN" and meta[ja]["member"] == "A" and meta[jb]["member"] == "B"
    macro("templA", "takılı gerilim sensörü")
    macro("templB", "batarya kapasite kaybı")
    macro("onsetB", meta[jb]["params"]["f_onset"])
    # hikâye: farkın son adımları (A ve B; V, I, ACT)
    lines = []
    DECK["story"] = []
    for k in range(ks - 5, ks + 3):
        ta, tb = toksA[1 + 5 * k:6 + 5 * k], toksB[1 + 5 * k:6 + 5 * k]
        mk = "" if np.array_equal(ta, tb) else "$\\bullet$"
        DECK["story"].append({"step": k, "A": [tokname(ta[i]) for i in (0, 1, 4)],
                              "B": [tokname(tb[i]) for i in (0, 1, 4)], "differ": not np.array_equal(ta, tb)})
        lines.append(f"{k} & {tt(tokname(ta[0]))} & {tt(tokname(ta[1]))} & {tt(tokname(ta[4]))} & "
                     f"{tt(tokname(tb[0]))} & {tt(tokname(tb[1]))} & {tt(tokname(tb[4]))} & {mk} \\\\")
    write("tab_story", "\n".join(lines))
    DECK["story_full"] = [{"step": k, "A": [tokname(t) for t in toksA[1 + 5 * k:6 + 5 * k]],
                           "B": [tokname(t) for t in toksB[1 + 5 * k:6 + 5 * k]]} for k in range(ks - 5, t0 + 1)]

    R = {r["i"]: r for r in main_rec}
    S_R = 2.0 ** -q.FR
    macro("FR", q.FR)
    macro("SR", thou(2 ** q.FR))

    # ---------------- komut 0: EMB16
    e = R[0]["out"]
    tid = int(main_toks[-1])
    macro("embId", tid)
    lines = [" & ".join(str(i) for i in range(8)) + " \\\\ \\midrule",
             " & ".join(f"${int(v)}$" for v in e[:8]) + " \\\\",
             " & ".join(f"${num(v * S_R, 3)}$" for v in e[:8]) + " \\\\"]
    write("tab_emb", "\n".join(lines))

    # ---------------- komut 1: NORM
    n1 = R[1]
    x = n1["inp"]
    macro("normSumSq", thou(int(sum(int(v) * int(v) for v in x))))
    macro("normE", thou(n1["o"]["E"]))
    macro("normQ", thou(n1["Q"]))
    macro("normK", thou(n1["o"]["K"]))
    macro("normk", n1["k"])
    macro("normRt", thou(n1["rt"]))
    macro("normInv", thou(n1["inv"]))
    macro("normShift", n1["o"]["shift"])
    rms = math.sqrt(sum((int(v) * S_R) ** 2 for v in x) / len(x))
    macro("normRms", num(rms, 4))
    macro("normRmsInt", thou(round(math.sqrt(sum(int(v) ** 2 for v in x) / len(x)))))
    i0 = 0
    macro("normXz", int(x[i0]))
    macro("normOutz", int(n1["out"][i0]))
    macro("normOutzExact", num(32 * int(x[i0]) / math.sqrt(sum(int(v) ** 2 for v in x) / len(x)), 2))
    # gerçek ölçek: A = round(32 * x / rms) (kanıt: K / (sqrt(n) 2^shift) = 1/32)
    sA = math.sqrt(n1["o"]["n"]) * 2 ** n1["o"]["shift"] / n1["o"]["K"]
    assert abs(sA - 1 / 32) < 1e-3, sA
    lines = [" & ".join(f"${int(v)}$" for v in n1["out"][:8]) + " \\\\",
             " & ".join(f"${num(32 * int(v) / math.sqrt(sum(int(w) ** 2 for w in x) / len(x)), 1)}$" for v in x[:8]) + " \\\\"]
    write("tab_norm", "\n".join(lines))

    # ---------------- komut 2: GEMV Q (çıkış 0 tam açılım)
    g = R[2]
    a, W0 = g["inp"], g["W"][0]
    prods = a * W0
    rows = []
    for blk in range(4):
        sl = slice(8 * blk, 8 * blk + 8)
        rows.append(f"$i$ & " + " & ".join(str(i) for i in range(8 * blk, 8 * blk + 8)) + " \\\\ \\midrule")
        rows.append(f"$a_i$ & " + " & ".join(f"${int(v)}$" for v in a[sl]) + " \\\\")
        rows.append(f"$w_{{0,i}}$ & " + " & ".join(f"${int(v)}$" for v in W0[sl]) + " \\\\")
        rows.append(f"çarpım & " + " & ".join(f"${int(v)}$" for v in prods[sl]) + " \\\\")
        if blk < 3:
            rows.append("\\addlinespace")
    write("tab_gemv_q0", "\n".join(rows))
    acc0 = int(g["acc"][0])
    assert acc0 == int(prods.sum()) + int(g["b"][0])
    m0, sh = int(g["m0"][0]), int(g["sh"][0])
    out0 = int(g["out"][0])
    assert out0 == max(-128, min(127, (acc0 * m0 + (1 << (sh - 1))) >> sh))
    macro("qAcc", thou(acc0))
    macro("qBias", int(g["b"][0]))
    macro("qMz", thou(m0))
    macro("qSh", sh)
    macro("qProd", thou(acc0 * m0 + (1 << (sh - 1))))
    macro("qTwoSh", thou(1 << (sh - 1)))
    macro("qOut", out0)
    macro("qReal", num(m0 / 2 ** sh, 6))
    macro("qFour", " ".join([f"({int(a[i])})({int(W0[i])})" for i in range(4)]))
    write("tab_qkv", "\n".join([
        "$Q$ (32) & " + " ".join(f"${int(v)}$" for v in R[2]["out"][:8]) + " \\dots \\\\",
        "$K$ (16) & " + " ".join(f"${int(v)}$" for v in R[3]["out"][:8]) + " \\dots \\\\",
        "$V$ (16) & " + " ".join(f"${int(v)}$" for v in R[4]["out"][:8]) + " \\dots \\\\"]))

    # ---------------- komut 5: ROPE (Q, kafa 0, ilk çift)
    rq = R[5]
    c, s_ = rq["c"], rq["s"]
    a0, b0 = int(rq["inp"][0]), int(rq["inp"][1])
    y0, y1 = int(rq["out"][0]), int(rq["out"][1])
    assert y0 == max(-128, min(127, (a0 * int(c[0]) - b0 * int(s_[0]) + (1 << 13)) >> 14))
    assert y1 == max(-128, min(127, (a0 * int(s_[0]) + b0 * int(c[0]) + (1 << 13)) >> 14))
    macro("ropeRow", pos % 256)
    macro("ropeC", thou(int(c[0])))
    macro("ropeS", thou(int(s_[0])))
    ang = math.atan2(int(s_[0]), int(c[0]))
    macro("ropeDeg", num(math.degrees(ang) % 360, 1))
    mrope = MODEL["rope"]["m"]
    macro("ropeM", ", ".join(str(v) for v in mrope))
    macro("ropeMz", mrope[0])
    macro("ropeA", a0)
    macro("ropeB", b0)
    macro("ropeYa", y0)
    macro("ropeYb", y1)
    macro("ropePer", MODEL["rope"]["period"])

    # ---------------- komut 7: KVSTORE
    T = q.T
    macro("kvAddrA", (0 * T + pos % T) * 2 + 0)
    macro("kvAddrB", (0 * T + pos % T) * 2 + 1)
    macro("kvAddrLa", (1 * T + pos % T) * 2 + 0)
    macro("kvAddrLb", (1 * T + pos % T) * 2 + 1)
    kv = R[7]
    macro("kvKzero", " ".join(str(int(v)) for v in kv["k"][:8]))
    macro("kvVzero", " ".join(str(int(v)) for v in kv["v"][:8]))

    # ---------------- komut 8 / 22: ATTN
    W = MODEL["band_window_per_layer"]
    macro("bandW", W)
    macro("bandLo", pos - W + 1)

    def attn_table(r, h, name, topn=8):
        H = r["heads"][h]
        E = H["E"]
        order = np.argsort(-H["e"], kind="stable")[:topn]
        lines = []
        DECK[name] = []
        for j in order:
            p = int(H["pos"][j])
            k_step = (p - 1) // 5
            DECK[name].append({"pos": p, "step": k_step, "tok": tokname(main_toks[p]), "s": int(H["s"][j]),
                               "e": int(H["e"][j]), "w": float(H["e"][j] / E)})
            lines.append(f"{p} & {k_step} & {tt(tokname(main_toks[p]))} & ${int(H['s'][j])}$ & ${int(H['m'] - H['s'][j])}$ & "
                         f"${int(H['e'][j])}$ & ${num(100 * H['e'][j] / E, 1)}$ \\\\")
        write(name, "\n".join(lines))
        top = float(H["e"][order].sum() / E)
        nz = int((H["e"] > 0).sum())
        return H, top, nz

    H0, top0, nz0 = attn_table(R[8], 0, "tab_attn_l0h0")
    macro("aLzMax", H0["m"])
    macro("aLzE", thou(H0["E"]))
    macro("aLzR", thou(H0["R"]))
    macro("aLzTop", num(100 * top0, 0))
    macro("aLzNz", nz0)
    macro("aLzCexp", thou(R[8]["o"]["CEXP"]))
    macro("aLzFexp", R[8]["o"]["FEXP"])
    macro("aLzY", " ".join(str(int(v)) for v in H0["y"]))
    macro("aLzQ", " ".join(str(int(v)) for v in H0["q"]))
    jtop = int(np.argmax(H0["e"]))
    macro("aLzTopPos", int(H0["pos"][jtop]))
    macro("aLzTopK", " ".join(str(int(v)) for v in H0["K"][jtop]))
    macro("aLzTopS", int(H0["s"][jtop]))
    # ikinci en büyük için LUT açılımı
    j2 = int(np.argsort(-H0["e"], kind="stable")[1])
    u2 = int(H0["u"][j2])
    macro("aLzSecPos", int(H0["pos"][j2]))
    macro("aLzSecD", int(H0["m"] - H0["s"][j2]))
    macro("aLzSecU", thou(u2))
    macro("aLzSecN", int(H0["n"][j2]))
    macro("aLzSecK", int(H0["k"][j2]))
    macro("aLzSecLut", thou(int(EXP_LUT[int(H0["k"][j2])])))
    macro("aLzSecE", thou(int(H0["e"][j2])))
    macro("aLzSecExact", num(2 ** 15 * 2.0 ** (-u2 / 2 ** R[8]["o"]["FEXP"]), 1))
    macro("aLzSecBase", num(H0["m"] - H0["s"][j2], 0))
    macro("aLzUnit", num(R[8]["o"]["CEXP"] / 2 ** R[8]["o"]["FEXP"], 6))
    # float karşılığı: aynı kafa, aynı konum
    with torch.no_grad():
        lgB, attsB = float_forward(mdl, torch.from_numpy(main_toks[None, :]).long())
        lgA, _ = float_forward(mdl, torch.from_numpy(other_toks[None, :]).long())
    pf = attsB[0][0, 0, pos, pos - W + 1:pos + 1].numpy()
    pi = H0["e"] / H0["E"]
    macro("aLzFloatTop", num(100 * float(pf[jtop]), 1))
    macro("aLzIntTop", num(100 * float(pi[jtop]), 1))
    macro("aLzMaxDiff", num(100 * float(np.abs(pf - pi).max()), 1))
    # A üyesinde aynı kafa (karşılaştırma)
    HA = {r["i"]: r for r in recA}[8]["heads"][0]
    ja_top = int(np.argmax(HA["e"]))
    macro("aLzApos", int(HA["pos"][ja_top]))
    macro("aLzAtok", tt(tokname(toksA[int(HA["pos"][ja_top])])))
    macro("aLzAw", num(100 * HA["e"][ja_top] / HA["E"], 1))
    macro("aLzBtok", tt(tokname(main_toks[int(H0["pos"][jtop])])))
    macro("aLzAsame", tt(tokname(toksA[int(H0["pos"][jtop])])))
    macro("aLzAwSame", num(100 * HA["e"][jtop] / HA["E"], 1))
    # katman 1: en yoğun kafa
    conc = [float(np.sort(Hh["e"])[-3:].sum() / Hh["E"]) for Hh in R[22]["heads"]]
    h1 = int(np.argmax(conc))
    H1, top1, nz1 = attn_table(R[22], h1, "tab_attn_l1")
    macro("aLoHead", h1)
    macro("aLoKv", H1["kv"])
    macro("aLoTop", num(100 * top1, 0))
    macro("aLoTopThree", num(100 * conc[h1], 0))
    macro("aLoNz", nz1)
    steps1 = sorted({(int(H1["pos"][j]) - 1) // 5 for j in np.argsort(-H1["e"])[:3]})
    macro("aLoSteps", ", ".join(str(v) for v in steps1))
    macro("aLoCexp", thou(R[22]["o"]["CEXP"]))

    # ---------------- komut 9: Wo radd
    r9 = R[9]
    write("tab_resid", "\n".join([
        "$R$ önce & " + " & ".join(f"${int(v)}$" for v in r9["before"][:6]) + " \\\\",
        "$+\\,W_o y$ & " + " & ".join(f"${int(v)}$" for v in r9["add"][:6]) + " \\\\",
        "$R$ sonra & " + " & ".join(f"${int(v)}$" for v in r9["out"][:6]) + " \\\\"]))

    # ---------------- komut 11–14: MLP, bir gizli birim
    r11, r12, r13, r14 = R[11], R[12], R[13], R[14]
    jj = int(np.argmax(np.abs(r13["out"])))
    macro("mlpJ", jj)
    macro("mlpPre", int(r11["pre"][jj]))
    macro("mlpF", int(r11["out"][jj]))
    macro("mlpG", int(r12["out"][jj]))
    macro("mlpProd", thou(int(r11["out"][jj]) * int(r12["out"][jj])))
    macro("mlpMz", thou(r13["o"]["m0"]))
    macro("mlpSh", r13["o"]["sh"])
    macro("mlpOut", int(r13["out"][jj]))
    lut = q.lut[11]
    macro("mlpLutAddr", int(r11["pre"][jj]) + 128)
    nzero = int((r13["out"] == 0).sum())
    macro("mlpZero", nzero)
    macro("mlpHidden", len(r13["out"]))

    # ---------------- komut 29–30: logitler ve karar
    LBd, LAd = LB[-1], LA[-1]
    s_logit = q.s_logit
    macro("sLogit", num(s_logit, 7))
    rows = []
    with torch.no_grad():
        pfB = torch.softmax(lgB[0, pos, :4], -1).numpy()
        pfA = torch.softmax(lgA[0, pos, :4], -1).numpy()
    piB = np.exp(LBd[:4] * s_logit); piB /= piB.sum()
    piA = np.exp(LAd[:4] * s_logit); piA /= piA.sum()
    for k in range(4):
        rows.append(f"{k} & {tt(ACTIONS[k])} & ${int(LBd[k])}$ & ${num(LBd[k] * s_logit, 2)}$ & ${num(100 * piB[k], 1)}$ & "
                    f"${num(100 * pfB[k], 1)}$ & ${int(LAd[k])}$ & ${num(100 * piA[k], 1)}$ \\\\")
    write("tab_logits", "\n".join(rows))
    DECK["logits"] = {"actions": list(ACTIONS), "B": [int(v) for v in LBd[:4]], "A": [int(v) for v in LAd[:4]],
                      "pB_int": piB.tolist(), "pB_float": pfB.tolist(), "pA_int": piA.tolist(), "s_logit": float(s_logit)}
    aB, aA = decide(LBd[:4]), decide(LAd[:4])
    macro("actB", tt(ACTIONS[aB]))
    macro("actA", tt(ACTIONS[aA]))
    macro("actBid", aB)
    macro("actAid", aA)
    accB = [ACTIONS[k] for k in range(4) if acc[jb, k]]
    accA = [ACTIONS[k] for k in range(4) if acc[ja, k]]
    assert acc[jb, aB] and acc[ja, aA] and aA != aB
    macro("accB", ", ".join(tt(a) for a in accB))
    macro("accA", ", ".join(tt(a) for a in accA))
    macro("fB", tt(ACTIONS[decide(lgB[0, pos, :4].numpy())]))
    assert decide(lgB[0, pos, :4].numpy()) == aB and decide(lgA[0, pos, :4].numpy()) == aA
    # final norm -> head: logit 0 açılımı yok, yalnız ilk 4 logit
    # ---------------- guard (karar adımının ölçümleri ile)
    vt, it, tt_ = (tokname(main_toks[pos - 3]), tokname(main_toks[pos - 2]), tokname(main_toks[pos - 1]))
    mode = int(main_toks[pos]) - 4
    lo = lambda n: int(EDGES[n[0]][int(n[1:]) - 1]) if int(n[1:]) > 0 else int(EDGES[n[0]][0]) - 1
    vcode, icode, tcode = lo(vt), lo(it), lo(tt_)
    ga, gm, gr, _ = guard.guard_scalar(aB, True, mode, vcode, icode, tcode, True, True, True, 0, 0)
    G = CONTRACT["guard"]["limits_raw"]
    macro("gVlow", thou(G["V_low_mV"]))
    macro("gIhigh", thou(G["I_high_mA"]))
    macro("gThigh", num(G["T_high_dC"] / 10, 1))
    macro("gMode", tt(MODES[mode]))
    macro("gApplied", tt(ACTIONS[ga]))
    macro("gModeAfter", tt(MODES[gm]))
    macro("gReason", ["OK", "FORCE", "LIM_VT", "LIM_I", "RESUME", "TIMEOUT", "INVALID", "DENY"][gr])
    macro("gV", tt(vt))
    macro("gI", tt(it))
    macro("gT", tt(tt_))
    macro("gVr", bin_range(vt))
    macro("gIr", bin_range(it))
    macro("gTr", bin_range(tt_))
    macro("actTok", tt(tokname(ga)))
    macro("actPos", pos + 1)

    # ---------------- çevrimler: bu tokenın komutları (t = pos) ve karar (4 token)
    memdir = os.path.join(ROOT, "mem", "decision", "lm_s0")
    prog, P = perf_model.program(memdir)

    def instr_cycles(o, t):
        c = perf_model.cycles([o], P, t)
        c.pop("FETCH"), c.pop("IO")
        v = sum(c.values())
        if o["op"] == "ATTN":
            v -= o["n0"] * 2 * ((t + 1) - min(t + 1, W))
        return v

    def tok_total(t):
        c = perf_model.cycles(prog, P, t)
        c["ATTN"] -= sum(o["n0"] * 2 * ((t + 1) - min(t + 1, W)) for o in prog if o["op"] == "ATTN")
        return sum(c.values()), c

    where = {"EMB16": "tables ROM $\\to$ R", "NORM": "R $\\to$ A", "ROPE": "Q/K (vrf)", "KVSTORE": "vrf $\\to$ kmem/vmem",
             "ATTN": "Q, kmem, vmem, sbuf $\\to$ B", "MUL": "F$\\odot$G $\\to$ F"}
    lines = []
    tot_instr = 0
    for i, o in enumerate(prog):
        if o["op"] == "END":
            continue
        c = instr_cycles(o, pos)
        tot_instr += c
        qo = q.ops[i]
        what = qo.get("lin", "") if o["op"] == "GEMV" else ""
        lines.append(f"{i} & {tt(o['op'])} & {tt(what)} & {where.get(o['op'], 'weights ROM, ' + qo.get('mode', ''))} & ${thou(c)}$ \\\\")
        DECK.setdefault("instr", []).append({"pc": i, "op": o["op"], "lin": what, "mode": qo.get("mode", ""), "cycles": c})
    write("tab_cycles", "\n".join(lines))
    total, br = tok_total(pos)
    assert total == tot_instr + br["FETCH"] + br["IO"]
    macro("cycTok", thou(total))
    macro("cycFetch", br["FETCH"] + br["IO"])
    macro("cycGemvPct", num(100 * br["GEMV"] / total, 0))
    macro("cycAttnPct", num(100 * br["ATTN"] / total, 0))
    macro("cycAttn", thou(br["ATTN"]))
    dec = sum(tok_total(t)[0] for t in range(pos - 3, pos + 1)) + 10
    macro("cycDec", thou(dec))
    macro("usDec", num(dec / 25, 0))
    macro("msDec", num(dec / 25e3, 2))
    macro("wdtMs", num(CONTRACT["guard"]["watchdog_cycles_25MHz"] / 25e3, 0))
    macro("wdtCyc", thou(CONTRACT["guard"]["watchdog_cycles_25MHz"]))
    macro("cycTokMin", thou(min(tok_total(t)[0] for t in range(pos + 1))))
    macro("cycTokMax", thou(max(tok_total(t)[0] for t in range(pos + 1))))
    if os.path.exists(rp):
        rr = json.load(open(rp))
        lo_, hi_ = min(tok_total(t)[0] for t in range(pos + 1)), max(tok_total(t)[0] for t in range(pos + 1))
        assert (rr["rtl"]["min_cycles"], rr["rtl"]["max_cycles"]) == (lo_, hi_), (rr["rtl"], lo_, hi_)

    # ---------------- parametreler
    sd = mdl.state_dict()
    groups = [("Embedding (çıkışla paylaşılan)", ["tok_embeddings.weight"]),
              ("Katman 0: RMSNorm kazançları (2 adet)", ["layers.0.attention_norm.weight", "layers.0.ffn_norm.weight"]),
              ("Katman 0: $W_q$ ($32\\times32$)", ["layers.0.wq.weight"]),
              ("Katman 0: $W_k$, $W_v$ ($16\\times32$ her biri)", ["layers.0.wk.weight", "layers.0.wv.weight"]),
              ("Katman 0: $W_o$ ($32\\times32$)", ["layers.0.wo.weight"]),
              ("Katman 0: $W_1$, $W_3$ ($168\\times32$), $W_2$ ($32\\times168$)", ["layers.0.w1.weight", "layers.0.w3.weight", "layers.0.w2.weight"]),
              ("Katman 1: aynısı", [k for k in sd if k.startswith("layers.1.")]),
              ("Son RMSNorm", ["norm.weight"])]
    lines, tot = [], 0
    seen = set()
    for lab, ks in groups:
        n = sum(sd[k].numel() for k in ks)
        seen |= set(ks)
        tot += n
        lines.append(f"{lab} & ${thou(n)}$ \\\\")
    assert sd["output.weight"].data_ptr() == sd["tok_embeddings.weight"].data_ptr()      # paylaşılan
    assert tot == rec["params"], (tot, rec["params"])
    lines.append(f"\\midrule toplam & ${thou(tot)}$ \\\\")
    write("tab_params", "\n".join(lines))
    macro("nParams", thou(tot))
    macro("nInt", thou(json.load(open(os.path.join(memdir, "dims.json")))["N_PARAMS"]))

    # ---------------- eğitim
    macro("trLr", num(rec["lr"], 3))
    macro("trSteps", thou(rec["steps"]))
    macro("trBatch", rec["batch"])
    macro("trMin", num(rec["seconds"] / 60, 0))
    macro("trDevice", "Apple MPS" if rec["device"] == "mps" else rec["device"])
    macro("trWd", num(rec["recipe"]["wd"], 2))
    macro("trWarm", rec["recipe"]["warmup"])
    macro("trClip", num(rec["recipe"]["clip"], 1))
    macro("trPair", num(rec["val"]["pair_acc"], 2))
    macro("trAcc", num(rec["val"]["acc"], 2))
    macro("trSeen", thou(rec["steps"] * rec["batch"]))
    man = json.load(open(os.path.join(ROOT, "sw", "decision", "manifests", "train_manifest.json")))
    z = np.load(os.path.join(ROOT, "data", "decision", "train", "train.npz"))
    macro("trEpisodes", thou(len(z["X"])))
    from contract import PAD
    lens = (z["X"] != PAD).sum(1)
    macro("trStepsMin", (int(lens.min()) - 1) // 5)
    macro("trStepsMax", (int(lens.max()) - 1) // 5)
    nlab = int((z["Y"] >= 0).sum())
    macro("trLabels", thou(nlab))
    macro("trPerEp", num(nlab / len(z["X"]), 0))
    cur = rec["curve"]
    macro("trLossFirst", num(cur[0]["loss"], 2))
    macro("trLossLast", num(cur[-1]["loss"], 2))
    macro("trLnFour", num(math.log(4), 2))
    ex = json.load(open(os.path.join(memdir, "export.json")))
    macro("qAgree", num(100 * ex["agreement_val"]["agree"], 2))
    macro("qN", ex["agreement_val"]["n"])
    macro("calN", ex["calibration"]["n"])
    _ = man

    # ---------------- bellek haritası (lm_s0 açık döngü kartının netlist'i)
    bram, lutram = memory_map()
    need = {"kmem": "RAMB36E1", "vmem": "RAMB36E1", "sbuf": "RAMB18E1", "u_w": "RAMB36E1", "u_t": "RAMB36E1",
            "u_p": "RAMB36E1"}
    for k, typ in need.items():
        assert typ in bram.get(k, {}), (k, bram)
    macro("bramK", bram["kmem"]["RAMB36E1"])
    macro("bramV", bram["vmem"]["RAMB36E1"])
    macro("bramS", bram["sbuf"]["RAMB18E1"])
    macro("bramW", bram["u_w"]["RAMB36E1"])
    macro("bramT", bram["u_t"]["RAMB36E1"])
    macro("bramP", bram["u_p"]["RAMB36E1"])
    macro("lutVrf", lutram.get("vrf", 0))
    macro("lutR", lutram.get("rmem", 0))
    macro("lutL", lutram.get("lmem", 0))
    pkg = open(os.path.join(memdir, "zoo_pkg.sv")).read()
    gp = lambda k: int(re.search(rf"localparam int\s+{k}\s*=\s*(\d+);", pkg)[1])
    macro("kdep", thou(gp("KDEP")))
    macro("kvKB", num(gp("KDEP") * 8 / 1024, 0))
    macro("wDepth", thou(gp("W_DEPTH")))
    macro("nbuf", gp("NBUF"))
    macro("engT", gp("T"))
    macro("nInstr", len([o for o in prog if o["op"] != "END"]))

    # ---------------- donanım ve doğrulama kayıtları
    hw = json.load(open(os.path.join(ROOT, "model", "decision", "hw.json")))
    macro("fmaxLm", num(hw["lm_s0_lm"]["pnr"]["fmax_mhz"], 1))
    macro("ramTotal", hw["lm_s0_lm"]["pnr"]["utilization"]["RAMB36E1_RAMB36E1"].split("/")[1])
    ns = hw["lm_s0_lm"]["netlist_sim"]
    assert ns["passed"]
    macro("netMatched", ns["matched"])
    macro("netScen", ns["scenarios"])
    macro("guardLut", hw["guard"]["yosys"]["lut"])
    macro("guardFf", hw["guard"]["yosys"]["ff"])
    dv = json.load(open(os.path.join(ROOT, "docs", "decision", "sonuclar", "diffverify.json")))
    assert dv["all_bit_exact"] and dv["unexplained_mismatches"] == 0
    macro("dvModels", len(dv["models"]))
    macro("dvTokens", thou(dv["models"]["lm_s0"]["tokens"]))
    macro("dvLogits", thou(dv["models"]["lm_s0"]["logits"]))
    attn_ops = [o for o in prog if o["op"] == "ATTN"]
    macro("attnCyc", thou(instr_cycles(attn_ops[0], pos)))
    macro("attnHeadCyc", instr_cycles(attn_ops[0], pos) // q.ops[8]["nh"])
    macro("gemvQCyc", instr_cycles(prog[2], pos))
    macro("gruParams", thou(sum(p.numel() for p in build(SPECS["gru"]).parameters())))
    macro("labH", CONTRACT["labeler"]["horizon"])
    macro("trBetas", "; ".join(num(b, 2) for b in rec["recipe"]["betas"]))
    # hikâye tablosundaki kovaların aralıkları
    used = []
    kd = t0 - meta[ja]["d"]
    for k in range(kd - 5, kd + 3):
        for tk in list(toksA[1 + 5 * k:3 + 5 * k]) + list(toksB[1 + 5 * k:3 + 5 * k]):
            n = tokname(tk)
            if n not in used:
                used.append(n)
    used.sort(key=lambda n: (n[0] != "V", int(n[1:])))
    macro("storyRanges", "; ".join(f"{tt(n)}: {bin_range(n)}" for n in used))

    # ---------------- sunum için ham sayılar
    DECK.update({
        "pair": int(chosen // 2), "t0": int(t0), "pos": int(pos), "diff_step": int(t0 - meta[ja]["d"]),
        "same_tail": int(pos - (5 + 5 * ks0)), "onset_B": int(meta[jb]["params"]["f_onset"]), "d": int(meta[ja]["d"]),
        "act": {"A": ACTIONS[aA], "B": ACTIONS[aB]}, "acc": {"A": accA, "B": accB},
        "guard": {"applied": ACTIONS[ga], "reason": ["OK", "FORCE", "LIM_VT", "LIM_I", "RESUME", "TIMEOUT", "INVALID",
                                                     "DENY"][gr], "mode_before": MODES[mode], "mode_after": MODES[gm]},
        "a_same_pos_w": float(HA["e"][jtop] / HA["E"]), "b_top_w_int": float(pi[jtop]), "b_top_w_float": float(pf[jtop]),
        "attn_max_diff": float(np.abs(pf - pi).max()), "l1_head": int(h1), "l1_kv": int(H1["kv"]),
        "cycles": {"token": int(total), "decision": int(dec), "breakdown": {k: int(v) for k, v in br.items()},
                   "token_min": int(min(tok_total(t)[0] for t in range(pos + 1))), "wdt": int(CONTRACT["guard"]["watchdog_cycles_25MHz"])},
        "mem": {"bram": bram, "lutram": lutram, "kdep": gp("KDEP"), "w_depth": gp("W_DEPTH"), "nbuf": gp("NBUF")},
        "model": {"params": int(tot), "layers": 2, "d": 32, "q_heads": 4, "kv_heads": 2, "head_dim": 8, "hidden": 168,
                  "window": int(W), "instr": len([o for o in prog if o["op"] != "END"])},
        "rtl": (json.load(open(rp)) if os.path.exists(rp) else None),
    })
    json.dump(DECK, open(os.path.join(GEN, "defter.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else int(o))

    with open(os.path.join(GEN, "sayilar.tex"), "w") as f:
        for k in sorted(MACROS):
            f.write(f"\\newcommand{{\\{k}}}{{{MACROS[k]}}}\n")
    print(f"çift #{chosen // 2}: A={tt(ACTIONS[aA])} B={tt(ACTIONS[aB])}, {len(MACROS)} makro, {GEN}")


if __name__ == "__main__":
    main()
