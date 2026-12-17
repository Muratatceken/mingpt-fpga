"""Çalışma el kitabı (report/el_kitabi): bütün şekiller, sayısal örnekler ve sayı tabloları.

    <anaconda python> figs.py            (make el-kitabi bunu çağırır)

Kural: kitaptaki her sayı buradan gelir. Örnekler küçük ama gerçekten hesaplanır (numpy / torch / quant.py'nin
kendi fonksiyonlarıyla); projeye ait sayılar repodaki JSON, checkpoint ve bellek görüntülerinden okunur.
Yalnız DOĞRULAMA bölümü okunur (data/decision/val); test bölümüne dokunulmaz.
Çıktı: gen/*.pdf (şekiller), gen/*.tex (tablolar, örnekler), gen/sayilar.tex (makrolar).
"""
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
GEN = os.path.join(HERE, "gen")
os.makedirs(GEN, exist_ok=True)
sys.path.insert(0, os.path.join(ROOT, "sw", "zoo"))
sys.path.insert(0, os.path.join(ROOT, "sw", "decision"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import perf_model  # noqa: E402  (sw/zoo)
import quant  # noqa: E402
from contract import MODEL, V_SIZE, tok_names  # noqa: E402
from models_dec import SPECS, build, periodic_rope  # noqa: E402
from models import merge_heads, rope_interleaved, split_heads  # noqa: E402
import train_policy  # noqa: E402

torch.set_num_threads(2)

# ----------------------------------------------------------------------------- stil
BLUE, ORANGE, PURPLE, GREEN = "#1F5FAD", "#C9762B", "#8A4FA8", "#2F8F5B"     # doğrulanmış sıra (dataviz)
INK, MUTED, RULE = "#1E2329", "#687080", "#B8BFC9"
METHOD_COLOR = {"lm": BLUE, "gru": ORANGE, "fsm": PURPLE, "rule": GREEN}
METHOD_NAME = {"lm": "LM", "gru": "GRU", "fsm": "FSM", "rule": "kural"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.edgecolor": RULE, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#E3E6EA",
    "grid.linewidth": 0.6, "legend.frameon": False, "lines.linewidth": 2.0, "savefig.bbox": "tight",
    "axes.formatter.use_locale": False, "pdf.fonttype": 42,
})
W_FULL, W_HALF = 6.2, 3.05

MACROS = {}


def macro(name, val):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    MACROS[name] = val


def save(fig, name):
    fig.savefig(os.path.join(GEN, name + ".pdf"))
    plt.close(fig)


def write(name, text):
    if name.startswith("ex_"):
        # ardışık \[ \] bloklarını tek bir gather* içinde topla (daha az dikey boşluk)
        text = re.sub(r"\n\\\]\n\\\[\n", r" \\\\[3pt]\n", text)
        text = re.sub(r"\\\[\n(.*?)\n\\\]", lambda mo: "\\begin{gather*}\n" + mo.group(1) + "\n\\end{gather*}",
                      text, flags=re.S)
    with open(os.path.join(GEN, name + ".tex"), "w") as f:
        f.write(text.rstrip() + "\n")


def comma(s):
    return s.replace(".", "{,}")


def m(x, nd=2):
    """sayı, matematik kipinde, ondalık virgül"""
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    s = f"{x:.{nd}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return comma(s)


def tnum(x, nd=2):
    """metin kipinde sayı (tablolar): $...$ içinde"""
    return f"${m(x, nd)}$"


def thou(n):
    """binlik ayırıcı ince boşluk"""
    s = f"{int(n):,}".replace(",", "\\,")
    return s


def bmat(M, nd=2):
    M = np.atleast_2d(np.asarray(M))
    rows = [" & ".join(m(v, nd) if not isinstance(v, str) else v for v in r) for r in M]
    return "\\begin{bmatrix}" + " \\\\ ".join(rows) + "\\end{bmatrix}"


def bvec(v, nd=2):
    return bmat(np.asarray(v).reshape(-1, 1), nd)


def rvec(v, nd=2):
    return bmat(np.asarray(v).reshape(1, -1), nd)


def load_json(*p):
    with open(os.path.join(ROOT, *p)) as f:
        return json.load(f)


# ============================================================================= 1. dil modeli temelleri
def ex_embedding():
    rng = np.random.default_rng(7)
    names = ["BOS", "V12", "I3", "T5", "MODE\\_N"]
    E = np.round(rng.normal(0, 0.6, (5, 3)), 2)
    k = 2
    onehot = np.zeros(5)
    onehot[k] = 1
    row = onehot @ E
    labels = "".join(rf"\texttt{{{n}}}\ & \\" for n in names)
    write("ex_embedding", rf"""
\[
E=\begin{{array}}{{r@{{\;}}l}}
{labels}
\end{{array}}\!\!{bmat(E)}
\]
\[
e_{{\texttt{{I3}}}}^{{\!\top}} E = {rvec(onehot, 0)}\,E = {rvec(row)} .
\]""")


def ex_softmax():
    z = np.array([2.0, 1.0, 0.1, -1.0])
    p = np.exp(z - z.max())
    p /= p.sum()
    y = 0
    ce = -math.log(p[y])
    big = z + 1000.0
    with np.errstate(over="ignore", invalid="ignore"):
        naive = np.exp(big) / np.exp(big).sum()
    zs = big - big.max()
    write("ex_softmax", rf"""
\[
z = {rvec(z, 1)},\quad e^{{z}} = {rvec(np.exp(z), 3)},\quad \textstyle\sum_j e^{{z_j}} = {m(np.exp(z).sum(), 3)}
\]
\[
p = \operatorname{{softmax}}(z) = {rvec(p, 3)} ,\qquad
\mathcal{{L}}_{{\mathrm{{CE}}}}(y{{=}}0) = -\ln p_0 = {m(ce, 3)} .
\]""")
    write("ex_softmax_big", rf"""
\[
z + 1000 = {rvec(big, 1)} \;\Rightarrow\; e^{{1000}} = \texttt{{{np.exp(1000.0) if False else 'inf'}}}
\ \text{{(float64)}}
\]
\[
z+1000-\max = {rvec(zs, 1)} \;\Rightarrow\; p = {rvec(np.exp(zs) / np.exp(zs).sum(), 3)} .
\]""")
    assert not np.isfinite(naive).all()
    macro("ceExample", m(ce, 3))


def ex_bigram():
    # üç kelimelik oyuncak sözlük: mod dizileri (N = NORMAL, K = KISITLI, G = GUVENLI)
    corpus = "NNNKKNNNNGGGKNNNKKKNNN"
    vocab = ["N", "K", "G"]
    idx = {c: i for i, c in enumerate(vocab)}
    Cn = np.zeros((3, 3), dtype=int)
    for a, b in zip(corpus, corpus[1:]):
        Cn[idx[a], idx[b]] += 1
    Pm = Cn / Cn.sum(1, keepdims=True)
    seq = "NNKKN"
    probs = [Pm[idx[a], idx[b]] for a, b in zip(seq, seq[1:])]
    nll = -np.mean(np.log(probs))
    ppl = math.exp(nll)
    prod_str = r" \cdot ".join(m(p_, 3) for p_ in probs)
    write("ex_bigram", rf"""
Oyuncak derlem: \texttt{{{corpus}}} ({len(corpus)} token, sözlük $\{{\texttt N,\texttt K,\texttt G\}}$).
Ardışık çiftler sayılır ($C_{{ab}}$ = $a$'dan sonra $b$ gelme sayısı) ve satırlar normalize edilir:
\[
C = {bmat(Cn)} \qquad\Rightarrow\qquad P(b\mid a) = \frac{{C_{{ab}}}}{{\sum_{{b'}} C_{{ab'}}}} = {bmat(Pm, 3)}
\]
(satır ve sütun sırası \texttt N, \texttt K, \texttt G). \texttt{{{seq}}} dizisinin ilk tokenı verildiğinde olasılığı
\[
P(\texttt{{{seq[1:]}}}\mid \texttt{{{seq[0]}}}) = {prod_str} = {m(float(np.prod(probs)), 4)},
\]
\[
\text{{NLL}} = -\tfrac14 \textstyle\sum \ln p = {m(nll, 3)},\qquad \text{{PPL}} = e^{{\text{{NLL}}}} = {m(ppl, 2)} .
\]""")


# ============================================================================= 2. RNN
def ex_rnn_step():
    Wxh = np.array([[0.5, -0.3], [0.8, 0.2]])
    Whh = np.array([[0.9, -0.4], [0.3, 0.7]])
    b = np.array([0.0, 0.1])
    h0 = np.zeros(2)
    x1, x2 = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    a1 = Wxh @ x1 + Whh @ h0 + b
    h1 = np.tanh(a1)
    a2 = Wxh @ x2 + Whh @ h1 + b
    h2 = np.tanh(a2)
    J2 = np.diag(1 - h2 ** 2) @ Whh
    write("ex_rnn", rf"""
\[
W_{{xh}} = {bmat(Wxh, 1)},\quad W_{{hh}} = {bmat(Whh, 1)},\quad b = {bvec(b, 1)},\quad h_0 = 0
\]
\[
x_1 = {bvec(x1, 0)}:\ \ h_1 = \tanh\bigl(W_{{xh}}x_1 + W_{{hh}}h_0 + b\bigr) = \tanh {bvec(a1)} = {bvec(h1, 3)}
\]
\[
x_2 = {bvec(x2, 0)}:\ \ h_2 = \tanh\bigl(W_{{xh}}x_2 + W_{{hh}}h_1 + b\bigr) = \tanh {bvec(a2, 3)} = {bvec(h2, 3)}
\]
\[
\frac{{\partial h_2}}{{\partial h_1}} = \operatorname{{diag}}(1-h_2^2)\,W_{{hh}} = {bmat(J2, 3)},\qquad
\bigl\|\tfrac{{\partial h_2}}{{\partial h_1}}\bigr\|_2 = {m(np.linalg.norm(J2, 2), 3)} .
\]""")


def ex_vanishing_scalar():
    rows = []
    for w in (0.5, 1.0, 2.0):
        h, g, out = 0.0, 1.0, {}
        for t in range(1, 51):
            h = math.tanh(w * h + 0.5)
            g *= w * (1 - h * h)
            if t in (1, 5, 10, 20, 50):
                out[t] = g
        rows.append((w, out))
    body = "\n".join(rf"$w={m(w, 1)}$ & " + " & ".join(f"${sci(v)}$" for v in out.values()) + r" \\"
                     for w, out in rows)
    write("tab_vanishing", body)


def sci(v, nd=2):
    """bilimsel gösterim, matematik kipi: 1{,}23\\cdot 10^{-4}"""
    if v == 0:
        return "0"
    e = int(math.floor(math.log10(abs(v))))
    if -2 <= e <= 2:
        return m(v, nd + max(0, -e))
    return f"{comma(f'{v / 10 ** e:.{nd}f}')}\\cdot 10^{{{e}}}"


def fig_vanishing():
    rng = np.random.default_rng(0)
    H, K = 32, 60
    W0 = rng.normal(0, 1, (H, H))
    W0 /= np.max(np.abs(np.linalg.eigvals(W0)))
    U = rng.normal(0, 0.5, (H, 4))
    xs = rng.normal(0, 1, (K, 4))
    fig, ax = plt.subplots(figsize=(W_FULL, 2.4))
    cases = [("tanh, ρ(W)=0,8", 0.8, True, BLUE), ("tanh, ρ(W)=1,0", 1.0, True, ORANGE),
             ("tanh, ρ(W)=1,5", 1.5, True, PURPLE), ("doğrusal, ρ(W)=1,1", 1.1, False, GREEN)]
    for lab, rho, nonlin, col in cases:
        W = rho * W0
        h = np.zeros(H)
        J = np.eye(H)
        ns = []
        for k in range(K):
            a = W @ h + U @ xs[k]
            h = np.tanh(a) if nonlin else a
            Jt = (np.diag(1 - h ** 2) @ W) if nonlin else W
            J = Jt @ J
            ns.append(np.linalg.norm(J, 2))
        ax.semilogy(np.arange(1, K + 1), ns, color=col, label=lab)
    ax.set_xlabel("geriye adım sayısı k")
    ax.set_ylabel(r"$\|\partial h_t/\partial h_{t-k}\|_2$")
    ax.legend(ncol=2, loc="lower left")
    save(fig, "fig_vanishing")


def fig_activations():
    x = np.linspace(-6, 6, 400)
    sg = 1 / (1 + np.exp(-x))
    th = np.tanh(x)
    fig, axs = plt.subplots(1, 2, figsize=(W_FULL, 2.0))
    axs[0].plot(x, sg, color=BLUE, label="sigmoid σ")
    axs[0].plot(x, th, color=ORANGE, label="tanh")
    axs[0].set_title("fonksiyon")
    axs[0].legend(loc="upper left")
    axs[1].plot(x, sg * (1 - sg), color=BLUE, label="σ′ ≤ 0,25")
    axs[1].plot(x, 1 - th ** 2, color=ORANGE, label="tanh′ ≤ 1")
    axs[1].set_title("türev")
    axs[1].legend(loc="upper left")
    for a in axs:
        a.set_xlabel("x")
    save(fig, "fig_activations")


# ============================================================================= 3. GRU / LSTM
def ex_gru_step():
    x = np.array([1.0, -1.0])
    h = np.array([0.5, -0.2])
    xh = np.concatenate([x, h])
    Wr = np.array([[0.4, 0.1, -0.3, 0.2], [-0.2, 0.5, 0.1, 0.6]])
    Wz = np.array([[0.3, -0.6, 0.2, 0.1], [0.1, 0.2, -0.4, 0.3]])
    Wc = np.array([[0.7, 0.2, 0.5, -0.1], [-0.3, 0.4, 0.2, 0.8]])
    sig = lambda a: 1 / (1 + np.exp(-a))
    r = sig(Wr @ xh)
    z = sig(Wz @ xh)
    hb = np.tanh(Wc @ np.concatenate([x, r * h]))
    hn = (1 - z) * h + z * hb
    write("ex_gru", rf"""
\[
x_t = {bvec(x, 1)},\quad h_{{t-1}} = {bvec(h, 1)}
\]
\[
W_r = {bmat(Wr, 1)},\quad W_z = {bmat(Wz, 1)}
\]
\[
W_{{\bar h}} = {bmat(Wc, 1)}\qquad (\text{{bias}}=0)
\]
\[
[x_t;h_{{t-1}}] = {bvec(xh, 1)}
\]
\[
r = \sigma(W_r [x_t;h_{{t-1}}]) = {bvec(r, 3)},\quad
z = \sigma(W_z [x_t;h_{{t-1}}]) = {bvec(z, 3)}
\]
\[
r\odot h_{{t-1}} = {bvec(r * h, 3)}
\]
\[
\bar h = \tanh\!\left(W_{{\bar h}}\begin{{bmatrix}} x_t \\ r\odot h_{{t-1}}\end{{bmatrix}}\right) = {bvec(hb, 3)}
\]
\[
h_t = (1-z)\odot h_{{t-1}} + z\odot \bar h = {bvec(hn, 3)} .
\]""")


def param_tables():
    lm = build(SPECS["lm"])
    gru = build(SPECS["gru"])
    n_lm = sum(p.numel() for p in lm.parameters())
    n_gru = sum(p.numel() for p in gru.parameters())
    sd = torch.load(os.path.join(ROOT, "model", "decision", "lm_s0.pt"), map_location="cpu")
    sg = torch.load(os.path.join(ROOT, "model", "decision", "gru_s0.pt"), map_location="cpu")
    assert sum(v.numel() for k, v in sd.items() if k != "output.weight") == n_lm
    assert sum(v.numel() for v in sg.values()) == n_gru
    macro("lmParams", thou(n_lm))
    macro("gruParams", thou(n_gru))
    C, Hd = 32, 168
    rows = [("tok\\_embeddings (çıkışla paylaşılan)", "64 \\times 32", 64 * 32),
            ("attention\\_norm (kazanç)", "32", 32), ("wq", "32 \\times 32", 1024), ("wk", "16 \\times 32", 512),
            ("wv", "16 \\times 32", 512), ("wo", "32 \\times 32", 1024), ("ffn\\_norm", "32", 32),
            ("w1, w3", "2 \\times 168 \\times 32", 2 * 5376), ("w2", "32 \\times 168", 5376)]
    per_layer = sum(r[2] for r in rows[1:])
    assert 64 * 32 + 2 * per_layer + C == n_lm
    lines = [rf"\texttt{{{a}}} & ${b}$ & ${thou(c)}$ \\" for a, b, c in rows[:1]]
    lines.append(r"\multicolumn{3}{@{}l}{\emph{katman başına} ($\times 2$)}\\")
    lines += [rf"\quad\texttt{{{a}}} & ${b}$ & ${thou(c)}$ \\" for a, b, c in rows[1:]]
    lines.append(rf"\quad katman toplamı & & ${thou(per_layer)}$ \\")
    lines.append(rf"\texttt{{norm}} (son) & $32$ & $32$ \\ \midrule")
    lines.append(rf"\textbf{{toplam}} & $2048 + 2\cdot {thou(per_layer)} + 32$ & $\mathbf{{{thou(n_lm)}}}$ \\")
    write("tab_params_lm", "\n".join(lines))
    e, H, V = 48, 82, 64
    g = [("start ($h_0$)", "82", H), ("wte", "64 \\times 48", V * e),
         ("xh\\_to\\_z, xh\\_to\\_r, xh\\_to\\_hbar", "3 \\times (82 \\times 130 + 82)", 3 * (H * (e + H) + H)),
         ("lm\\_head", "64 \\times 82 + 64", V * H + V)]
    assert sum(x[2] for x in g) == n_gru
    lines = [rf"\texttt{{{a}}} & ${b}$ & ${thou(c)}$ \\" for a, b, c in g]
    lines.append(rf"\midrule \textbf{{toplam}} & & $\mathbf{{{thou(n_gru)}}}$ \\")
    write("tab_params_gru", "\n".join(lines))
    # GEMV MAC sayısı (token başına) ve ağırlık sözcükleri
    macs_layer = C * C + 2 * C * 16 + C * C + 3 * C * Hd
    macs = 2 * macs_layer + C * V
    macro("lmMacsLayer", thou(macs_layer))
    macro("lmMacs", thou(macs))
    gmacs = 3 * (e + H) * H + H * V
    macro("gruMacs", thou(gmacs))
    return macs, gmacs


# ============================================================================= 4. attention
def ex_attention():
    Q = np.array([[1.0, 0.0], [0.5, 1.0], [1.0, 1.0]])
    K = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]])
    V = np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 1.0]])
    d = 2
    S = Q @ K.T / math.sqrt(d)
    mask = np.tril(np.ones((3, 3), dtype=bool))
    Sm = np.where(mask, S, -np.inf)
    A = np.exp(Sm - Sm.max(1, keepdims=True))
    A /= A.sum(1, keepdims=True)
    O = A @ V
    Smt = [[m(S[i, j], 3) if mask[i, j] else r"-\infty" for j in range(3)] for i in range(3)]
    write("ex_attention", rf"""
\[
Q = {bmat(Q, 1)},\quad K = {bmat(K, 1)},\quad V = {bmat(V, 1)}\qquad (n=3,\ d_k=2)
\]
\[
S = \frac{{QK^{{\top}}}}{{\sqrt{{2}}}} = {bmat(S, 3)}
\;\xrightarrow{{\text{{causal mask}}}}\;
{bmat(np.array(Smt, dtype=object))}
\]
\[
A = \operatorname{{softmax}}_{{\text{{satır}}}}(S) = {bmat(A, 3)},\qquad
O = AV = {bmat(O, 3)} .
\]""")
    macro("attRowThree", ", ".join(m(a, 3) for a in A[2]))


def ex_masks():
    T, W = 8, 3
    i = np.arange(T)
    rel = i[:, None] - i[None, :]
    band = ((rel >= 0) & (rel < W)).astype(int)
    two = ((band @ band) > 0).astype(int)
    write("ex_masks", rf"""
\[
M^{{(W=3)}} = {bmat(band)}\quad
\mathbf{{1}}\bigl[(M^{{(W=3)}})^2 > 0\bigr] = {bmat(two)}
\]""")
    assert two[T - 1].sum() == 2 * (W - 1) + 1


def ex_rope():
    P, mk = MODEL["rope"]["period"], MODEL["rope"]["m"]
    th = 2 * math.pi * mk[0] / P
    q = np.array([1.0, 0.5])
    k = np.array([0.8, -0.2])
    R = lambda a: np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    rows = []
    for (mm, nn) in ((3, 1), (10, 8), (100, 98), (5, 4), (11, 1)):
        rows.append((mm, nn, (R(mm * th) @ q) @ (R(nn * th) @ k)))
    lines = "\n".join(rf"${mm}$ & ${nn}$ & ${mm - nn}$ & ${m(v, 4)}$ \\" for mm, nn, v in rows)
    write("tab_rope", lines)
    assert abs(rows[0][2] - rows[1][2]) < 1e-12 and abs(rows[0][2] - rows[2][2]) < 1e-12
    assert abs(rows[0][2] - rows[4][2]) < 1e-12 and abs(rows[0][2] - rows[3][2]) > 1e-3   # tek frekansın periyodu 8
    macro("ropeThetaFast", r"\pi/4")
    assert abs(th - math.pi / 4) < 1e-12
    periods = [P // x for x in mk]
    macro("ropePeriods", ", ".join(str(p) for p in periods))


def fig_rope():
    P, mk = MODEL["rope"]["period"], MODEL["rope"]["m"]
    rng = np.random.default_rng(3)
    q = rng.normal(size=8)
    k = rng.normal(size=8)
    cos, sin = periodic_rope(8)
    cos, sin = cos.numpy(), sin.numpy()

    def rot(x, t):
        y = x.copy()
        c, s = cos[t % P], sin[t % P]
        for i in range(4):
            a, b = x[2 * i], x[2 * i + 1]
            y[2 * i], y[2 * i + 1] = a * c[i] - b * s[i], a * s[i] + b * c[i]
        return y

    fig, axs = plt.subplots(1, 2, figsize=(W_FULL, 2.2), gridspec_kw=dict(width_ratios=[1.15, 1]))
    rr = np.arange(0, 257)
    for k_, (mk_, col) in enumerate(zip(mk, (BLUE, ORANGE, PURPLE, GREEN))):
        axs[0].plot(rr, np.cos(2 * np.pi * mk_ * rr / P), color=col, lw=1.0 if k_ == 0 else 1.6,
                    label=f"m = {mk_} (periyot {P // mk_})")
    axs[0].set_xlabel("göreli uzaklık r (token)")
    axs[0].set_ylabel(r"$\cos(\theta_k r)$")
    axs[0].set_xticks([0, 64, 128, 192, 256])
    axs[0].legend(loc="lower center", fontsize=6.8, ncol=2, bbox_to_anchor=(0.5, 1.0))
    rs = np.arange(0, 64)
    d700 = [rot(q, 700) @ rot(k, 700 - r) for r in rs]
    d300 = [rot(q, 300 + 256) @ rot(k, 300 - r) for r in rs]
    axs[1].plot(rs, d700, color=BLUE, lw=1.4, label="m − n = r  (m = 700)")
    axs[1].plot(rs, d300, color=ORANGE, lw=0, marker="o", ms=2.6, label="m − n = r + 256")
    axs[1].set_xlabel("r (bant içi, 0 … 63)")
    axs[1].set_ylabel(r"$\langle R_m q,\, R_n k\rangle$")
    axs[1].legend(loc="lower center", fontsize=6.8, ncol=1, bbox_to_anchor=(0.5, 1.0))
    assert np.allclose(d700, d300, atol=1e-3)          # float32 açı tablosu (~1e-5 rad)
    save(fig, "fig_rope")


def fig_masks():
    T, W = 24, 6
    i = np.arange(T)
    rel = i[:, None] - i[None, :]
    causal = (rel >= 0).astype(float)
    band = ((rel >= 0) & (rel < W)).astype(float)
    two = ((band @ band) > 0).astype(float)
    fig, axs = plt.subplots(1, 3, figsize=(W_FULL, 2.25))
    for a, M, t in zip(axs, (causal, band, two), ("nedensel (tam)", f"bantlı, W = {W}", "iki bantlı katman")):
        a.imshow(M, cmap=matplotlib.colors.ListedColormap(["white", BLUE]), vmin=0, vmax=1)
        a.set_title(t)
        a.set_xticks([0, T - 1])
        a.set_yticks([0, T - 1])
        a.set_xlabel("anahtar j")
        a.grid(False)
    axs[0].set_ylabel("sorgu i")
    axs[2].annotate("", xy=(T - 1 - 2 * (W - 1) - 0.5, T - 1), xytext=(T - 0.5, T - 1),
                    arrowprops=dict(arrowstyle="<->", color="white", lw=1.2))
    axs[2].text(T - 1 - (W - 1) - 2.5, T - 2.2, f"{2 * (W - 1) + 1} token", ha="center", va="bottom", color="white",
                fontsize=7.5, fontweight="bold")
    save(fig, "fig_masks")


# ============================================================================= 5. RMSNorm, SwiGLU
def ex_rmsnorm():
    x = np.array([1.0, -2.0, 3.0, 0.5])
    g = np.array([1.0, 0.5, 1.0, 2.0])
    r = math.sqrt((x ** 2).mean() + 1e-5)
    y = x / r * g
    write("ex_rmsnorm", rf"""
\[
x = {rvec(x, 1)},\qquad \operatorname{{rms}}(x) = \sqrt{{\tfrac14\textstyle\sum x_i^2 + \varepsilon}} = {m(r, 4)}
\]
\[
\hat x = x/\operatorname{{rms}}(x) = {rvec(x / r, 3)},\qquad \|\hat x\|_2 = {m(np.linalg.norm(x / r), 3)} = \sqrt{{4}}
\]
\[
g = {rvec(g, 1)}\ \Rightarrow\ y = \hat x \odot g = {rvec(y, 3)} .
\]""")


def ex_swiglu():
    f = np.array([1.0, -0.5])
    W1 = np.array([[0.8, 0.2], [-0.5, 1.0], [0.3, 0.3]])
    W3 = np.array([[0.5, -1.0], [1.0, 0.0], [-0.4, 0.6]])
    W2 = np.array([[1.0, 0.0, -1.0], [0.5, 0.5, 0.5]])
    a = W1 @ f
    s = a / (1 + np.exp(-a))
    b = W3 @ f
    hdn = s * b
    out = W2 @ hdn
    write("ex_swiglu", rf"""
\[
W_1 = {bmat(W1, 1)},\quad W_3 = {bmat(W3, 1)},\quad W_2 = {bmat(W2, 1)},\quad f = {bvec(f, 1)}
\]
\[
W_1 f = {bvec(a, 2)},\quad \operatorname{{SiLU}}(W_1 f) = {bvec(s, 3)},\quad W_3 f = {bvec(b, 2)}
\]
\[
u = \operatorname{{SiLU}}(W_1 f)\odot W_3 f = {bvec(hdn, 3)},\qquad \operatorname{{FFN}}(f) = W_2 u = {bvec(out, 3)}
\]""")


# ============================================================================= 6. karar problemi: gerçek model
def load_lm(name="lm_s0"):
    rec = load_json("model", "decision", f"{name}.json")
    mdl = build(rec["spec"])
    mdl.load_state_dict(torch.load(os.path.join(ROOT, "model", "decision", f"{name}.pt"), map_location="cpu"))
    return mdl.eval()


def lm_forward(mdl, emb, keep_att=False):
    """DecisionLlama.forward, embedding'den itibaren; isteğe bağlı attention olasılıkları."""
    L = emb.shape[1]
    pos = torch.arange(L) % mdl.cos.shape[0]
    c, s = mdl.cos[pos], mdl.sin[pos]
    x = emb
    atts = []
    for b in mdl.layers:
        a = b["attention_norm"](x)
        q = rope_interleaved(split_heads(b["wq"](a), mdl.n_head), c, s)
        k = rope_interleaved(split_heads(b["wk"](a), mdl.n_kv), c, s)
        v = split_heads(b["wv"](a), mdl.n_kv)
        rep = mdl.n_head // mdl.n_kv
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        i = torch.arange(L)
        rel = i[:, None] - i[None, :]
        att = att.masked_fill(~((rel >= 0) & (rel < mdl.W)), float("-inf"))
        pr = F.softmax(att, -1)
        if keep_att:
            atts.append(pr.detach())
        x = x + b["wo"](merge_heads(pr @ v))
        f = b["ffn_norm"](x)
        x = x + b["w2"](F.silu(b["w1"](f)) * b["w3"](f))
    return mdl.output(mdl.norm(x)), atts


def load_gru(name="gru_s0"):
    rec = load_json("model", "decision", f"{name}.json")
    mdl = build(rec["spec"])
    mdl.load_state_dict(torch.load(os.path.join(ROOT, "model", "decision", f"{name}.pt"), map_location="cpu"))
    return mdl.eval()


def gru_forward(mdl, emb):
    B, T, _ = emb.shape
    h = mdl.start.expand(B, -1)
    hs = []
    for t in range(T):
        h = mdl.step(emb[:, t], h)
        hs.append(h)
    return mdl.lm_head(torch.stack(hs, 1))


def val_data():
    seq, y, acc, meta = train_policy.load_val("val")
    return seq, y, acc, meta


def decide(l4):
    return 3 - int(np.argmax(np.asarray(l4)[::-1]))


def ex_tokens(seq, meta):
    names = tok_names()
    j = 0
    pos = 4 + 5 * meta[j]["t0"]
    show = list(range(0, 11)) + list(range(pos - 4, pos + 1))
    cells = []
    for p_ in show:
        nm = names[int(seq[j, p_])].replace("_", "\\_")
        role = "BOS" if p_ == 0 else ("V", "I", "T", "MODE", "ACT")[(p_ - 1) % 5]
        step = "" if p_ == 0 else str((p_ - 1) // 5)
        cells.append((str(p_), step, role, str(int(seq[j, p_])), nm))
    rows = [rf"{a} & {b} & {c} & {d} & \texttt{{{e}}} \\" for a, b, c, d, e in cells]
    write("tab_tokens_a", "\n".join(rows[:11]))
    write("tab_tokens_b", "\n".join(rows[11:]))
    macro("decPos", str(pos))
    macro("tZero", str(meta[j]["t0"]))


def fig_influence(seq, meta):
    """karar logitinin geçmişteki her tokenın embedding'ine göre gradyan normu (doğrulama senaryoları)."""
    lm, gru = load_lm(), load_gru()
    rng = np.random.default_rng(11)
    pick = rng.choice(len(seq), 48, replace=False)
    pos = 4 + 5 * meta[0]["t0"]
    res = {}
    for name, mdl in (("lm", lm), ("gru", gru)):
        G = []
        for j in pick:
            idx = torch.from_numpy(seq[j:j + 1, :pos + 1]).long()
            wte = mdl.tok_embeddings if name == "lm" else mdl.wte
            emb = wte(idx).detach().requires_grad_(True)
            out = lm_forward(mdl, emb)[0] if name == "lm" else gru_forward(mdl, emb)
            l4 = out[0, pos, :4]
            a = decide(l4.detach().numpy())
            l4[a].backward()
            g = emb.grad[0].norm(dim=-1).numpy()[::-1]          # r = 0 karar tokenı
            G.append(g)
        res[name] = np.array(G)
    r = np.arange(pos + 1)
    fig, ax = plt.subplots(figsize=(W_FULL, 2.5))
    floor = 1e-7
    for name in ("gru", "lm"):
        med = np.median(res[name], 0)
        q1, q3 = np.quantile(res[name], [0.25, 0.75], 0)
        lim = 127 if name == "lm" else len(r)
        ax.fill_between(r[:lim], q1[:lim], q3[:lim], color=METHOD_COLOR[name], alpha=0.15, lw=0)
        lim = 127 if name == "lm" else len(r)
        ax.semilogy(r[:lim], med[:lim], color=METHOD_COLOR[name], lw=1.6, label=METHOD_NAME[name])
    ax.axvline(126.5, color=MUTED, lw=0.9, ls="--")
    ax.text(131, 0.25, "r ≥ 127: LM için gradyan\ntam olarak 0 (log eksende yok)", color=MUTED, fontsize=7.5)
    ax.set_xlabel("karar tokenından geriye uzaklık r (token; 5 token = 1 adım)")
    ax.set_ylabel(r"$\|\partial z_{a^*} / \partial e_{i-r}\|_2$ (medyan)")
    ax.legend(loc="lower left")
    save(fig, "fig_influence")
    lm_beyond = float(np.abs(res["lm"][:, 127:]).max())
    gru_beyond = float(np.median(res["gru"][:, 127:]))
    assert lm_beyond == 0.0, lm_beyond
    macro("inflN", str(len(pick)))
    gm, lmm = np.median(res["gru"], 0), np.median(res["lm"], 0)
    macro("gruInflNear", sci(gm[1:5].mean(), 1))
    macro("gruInflFar", sci(gm[127:].mean(), 1))
    macro("lmInflWin", sci(lmm[1:127].mean(), 1))
    return gru_beyond


def fig_attention_maps(seq, acc, meta):
    lm = load_lm()
    pos = 4 + 5 * meta[0]["t0"]
    # BAT_SEN, d = 8, iki üye de doğru: ilk uygun çift
    chosen = None
    for j in range(0, len(seq), 2):
        mt = meta[j]
        if mt["template"] == "BAT_SEN" and mt["d"] == 8:
            ok = True
            for jj in (j, j + 1):
                with torch.no_grad():
                    lg = lm_forward(lm, lm.tok_embeddings(torch.from_numpy(seq[jj:jj + 1, :pos + 1]).long()))[0]
                ok &= bool(acc[jj, decide(lg[0, pos, :4].numpy())])
            if ok:
                chosen = j
                break
    assert chosen is not None
    names = tok_names()
    fig, axs = plt.subplots(2, 1, figsize=(W_FULL, 3.9), sharex=True, constrained_layout=True)
    first = pos - 63
    for ax, jj, memb in zip(axs, (chosen, chosen + 1), ("A", "B")):
        idx = torch.from_numpy(seq[jj:jj + 1, :pos + 1]).long()
        with torch.no_grad():
            lg, atts = lm_forward(lm, lm.tok_embeddings(idx), keep_att=True)
        rows = []
        for li, at in enumerate(atts):
            for h in range(at.shape[1]):
                rows.append(at[0, h, pos, first:pos + 1].numpy())
        M = np.array(rows)
        im = ax.imshow(M, aspect="auto", cmap="Blues", vmin=0, vmax=0.6)
        ax.set_yticks(range(8))
        ax.set_yticklabels([f"K{l} H{h}" for l in range(2) for h in range(4)], fontsize=6.5)
        a = decide(lg[0, pos, :4].numpy())
        ax.set_title(f"üye {memb}: karar = {['NORMAL', 'YUKU_KAPAT', 'KISITLI_MOD', 'GUVENLI_MOD'][a]}",
                     fontsize=8.5, loc="left")
        ax.grid(False)
        # adım sınırları (BOS'tan sonra her 5 token)
        for p_ in range(first, pos + 1):
            if (p_ - 1) % 5 == 0:
                ax.axvline(p_ - first - 0.5, color="white", lw=0.6)
        k0 = meta[jj]["t0"]
        dstep = k0 - meta[jj]["d"]
        lo = 1 + 5 * dstep - first
        if lo >= 0:
            ax.add_patch(matplotlib.patches.Rectangle((lo - 0.5, -0.5), 5, 8, fill=False, ec=ORANGE, lw=1.4))
    ticks = [p_ - first for p_ in range(first, pos + 1) if (p_ - 1) % 5 == 0]
    axs[1].set_xticks(ticks)
    axs[1].set_xticklabels([str((p_ + first - 1) // 5) for p_ in ticks], fontsize=6.5)
    axs[1].set_xlabel(f"adım (her adım V I T MODE ACT; konum {first} … {pos}, karar tokenı = son sütun)")
    cb = fig.colorbar(im, ax=axs, shrink=0.6, pad=0.015)
    cb.set_label("attention ağırlığı", fontsize=7.5)
    cb.ax.tick_params(labelsize=6.5)
    save(fig, "fig_attention_maps")
    mt = meta[chosen]
    macro("attPairTemplate", mt["template"].replace("_", "\\_"))
    macro("attPairD", str(mt["d"]))
    macro("attPairIndex", str(chosen // 2))


def fig_training():
    import glob
    fig, ax = plt.subplots(figsize=(W_FULL, 2.3))
    for name in ("lm", "gru"):
        for k, f in enumerate(sorted(glob.glob(os.path.join(ROOT, "model", "decision", "runs", "v1", f"{name}_lr0.001_s*.json")))):
            r = json.load(open(f))
            st = [c["step"] for c in r["curve"]]
            pa = [c["val_pair_acc"] for c in r["curve"]]
            ax.plot(st, pa, color=METHOD_COLOR[name], lw=1.4, alpha=0.9, marker="o", ms=3,
                    label=f"{METHOD_NAME[name]} (3 tohum)" if k == 0 else None)
    ax.set_xlabel("eğitim adımı (batch = 64 bölüm)")
    ax.set_ylabel("doğrulama çift doğruluğu")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    save(fig, "fig_training")
    rec = load_json("model", "decision", "lm_s0.json")
    macro("trLr", m(rec["lr"], 3))
    macro("trSteps", thou(rec["steps"]))
    macro("trBatch", str(rec["batch"]))
    macro("trWd", m(train_policy.WD, 2))
    macro("trWarmup", str(train_policy.WARMUP))
    macro("trBetaOne", m(train_policy.BETAS[0], 2))
    macro("trBetaTwo", m(train_policy.BETAS[1], 2))
    macro("trClip", m(train_policy.CLIP, 1))
    tm = load_json("sw", "decision", "manifests", "train_manifest.json")
    macro("trEpisodes", thou(tm["n_episodes"]))
    macro("trLabels", thou(tm["n_labels"]))
    ld = np.array(tm["label_dist"], dtype=float)
    ld /= ld.sum()
    for nm, v in zip(("Normal", "Yuk", "Kisitli", "Guvenli"), ld):
        macro("trDist" + nm, comma(f"{100 * v:.1f}"))
    vm = load_json("sw", "decision", "manifests", "val_manifest.json")
    macro("valPairs", str(vm["n_pairs"]))
    macro("valScen", str(vm["n_scenarios"]))
    sec = {n: [load_json("model", "decision", f"{n}_s{s}.json")["seconds"] for s in range(3)] for n in ("lm", "gru")}
    macro("trLmMin", str(round(min(sec["lm"]) / 60)))
    macro("trLmMax", str(round(max(sec["lm"]) / 60)))
    macro("trGruMin", str(round(min(sec["gru"]) / 60)))


def fig_val_results():
    vr = load_json("docs", "decision", "sonuclar", "val_results.json")
    ds = (2, 8, 16, 32)
    fig, ax = plt.subplots(figsize=(W_FULL, 2.3))
    order = ("rule", "fsm", "gru", "lm")
    wbar = 0.19
    for k, meth in enumerate(order):
        vals = [vr[meth]["by_mean"][f"all/d{d}"] for d in ds]
        xs = np.arange(len(ds)) + (k - 1.5) * wbar
        ax.bar(xs, vals, width=wbar * 0.9, color=METHOD_COLOR[meth], label=METHOD_NAME[meth])
        if meth == "lm":
            ax.text(xs[-1], 0.03, "0,00", ha="center", fontsize=7, color=INK)
        if meth == "rule":
            for x_ in xs:
                ax.text(x_, 0.03, "0", ha="center", fontsize=7, color=INK)
    ax.set_xticks(range(len(ds)))
    ax.set_xticklabels([f"d = {d}" for d in ds])
    ax.set_ylabel("çift doğruluğu")
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    save(fig, "fig_val_by_d")
    lines = []
    for meth in order:
        r = vr[meth]
        sd = f" \\pm {m(r['pair_sd'], 3)}" if r["pair_sd"] > 0 else ""
        lines.append(f"{METHOD_NAME[meth]} & {tnum(r['acc_mean'], 3)} & ${m(r['pair_mean'], 3)}{sd}$ & "
                     + " & ".join(tnum(r["by_mean"][f"all/d{d}"], 2) for d in ds) + r" \\")
    write("tab_val", "\n".join(lines))
    for meth in order:
        macro("pair" + {"rule": "Rule", "fsm": "Fsm", "gru": "Gru", "lm": "Lm"}[meth], m(vr[meth]["pair_mean"], 2))
    macro("lmDThirtyTwo", m(vr["lm"]["by_mean"]["all/d32"], 2))
    macro("gruDThirtyTwo", m(vr["gru"]["by_mean"]["all/d32"], 2))


def int8_tables():
    rows = []
    for nm in ("lm_s0", "lm_s1", "lm_s2", "gru_s0", "gru_s1", "gru_s2"):
        a = load_json("mem", "decision", nm, "export.json")["agreement_val"]
        rows.append(f"\\texttt{{{nm.replace('_', chr(92) + '_')}}} & ${a['n']}$ & {tnum(a['agree'], 4)} & ${a['n_disagree']}$ & "
                    f"{tnum(a['agree_margin_ge_0p2'], 3)} & {tnum(a['float_acc'], 3)} & {tnum(a['int_acc'], 3)} \\\\")
    write("tab_int8", "\n".join(rows))
    dr = load_json("docs", "decision", "sonuclar", "int8_drift.json")
    bins = list(dr["lm_s0"]["bins"].keys())
    fig, ax = plt.subplots(figsize=(W_FULL, 2.3))
    growth = {}
    base = ("lm_s0", "lm_s1", "lm_s2", "gru_s0", "gru_s1", "gru_s2")   # Proje I modelleri (INT8 durum)
    for nm in base:
        v = dr[nm]
        q = [v["bins"][b]["q95"] for b in bins]
        growth[nm] = q[-1] / q[0]
        fam = nm.split("_")[0]
        ax.plot(range(len(bins)), q, color=METHOD_COLOR[fam], marker="o", ms=3.5, lw=1.4,
                label=f"{METHOD_NAME[fam]} (3 tohum)" if nm.endswith("s0") else None)
    hs = [f"gru_s{k}_h16" for k in range(3) if f"gru_s{k}_h16" in dr]       # Proje II S4: 16 bit GRU durumu
    for nm in hs:
        q = [dr[nm]["bins"][b]["q95"] for b in bins]
        growth[nm] = q[-1] / q[0]
        ax.plot(range(len(bins)), q, color=GREEN, ls="--", marker="s", ms=3, lw=1.2,
                label="GRU, 16 bit durum (3 tohum)" if nm.startswith("gru_s0") else None)
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([f"adım {b}" for b in bins])
    ax.set_ylabel("logit hatası, %95'lik değer")
    ax.legend(loc="upper left")
    save(fig, "fig_int8_drift")
    rows = []
    for k in range(3):
        a8 = load_json("mem", "decision", f"gru_s{k}", "export.json")["agreement_val"]
        a16 = load_json("mem", "decision", f"gru_s{k}_h16", "export.json")["agreement_val"]
        q8, q16 = (dr[n]["bins"][bins[-1]]["q95"] for n in (f"gru_s{k}", f"gru_s{k}_h16"))
        rows.append(rf"\texttt{{gru\_s{k}}} & {tnum(a8['agree'], 3)} & {tnum(a16['agree'], 3)} & {tnum(a8['int_acc'], 3)} & "
                    rf"{tnum(a16['int_acc'], 3)} & {tnum(q8, 2)} & {tnum(q16, 2)} & "
                    rf"{tnum(growth[f'gru_s{k}'], 1)} & {tnum(growth[f'gru_s{k}_h16'], 1)} \\")
        macro("hsAgree" + "ABC"[k], m(a16["agree"], 3))
    write("tab_hs16", "\n".join(rows))
    hs_g = [growth[k] for k in hs]
    macro("driftHsLo", m(min(hs_g), 1))
    macro("driftHsHi", m(max(hs_g), 1))
    lm_g = [growth[k] for k in growth if k.startswith("lm")]
    gr_g = [growth[k] for k in growth if k.startswith("gru") and not k.endswith("h16")]
    macro("driftLmLo", m(min(lm_g), 1))
    macro("driftLmHi", m(max(lm_g), 1))
    macro("driftGruLo", m(min(gr_g), 1))
    macro("driftGruHi", m(max(gr_g), 1))


# ============================================================================= 7. nicemleme örnekleri (quant.py fonksiyonlarıyla)
def ex_quant():
    x = np.array([0.31, -1.27, 0.05, 2.54, -0.66])
    s = np.abs(x).max() / 127
    q = np.round(x / s).astype(int)
    xr = q * s
    write("ex_quant", rf"""
\[
x = {rvec(x)},\quad s = \frac{{\max_i |x_i|}}{{127}} = \frac{{2{{,}}54}}{{127}} = {m(s, 4)}
\]
\[
q = \operatorname{{round}}(x/s) = {rvec(q)}
\]
\[
\hat x = s\,q = {rvec(xr, 4)}
\]
\[
\max_i |x_i-\hat x_i| = {m(np.abs(x - xr).max(), 4)} \le s/2 = {m(s / 2, 4)} .
\]""")


def ex_gemv():
    W = np.array([[0.20, -0.45, 0.10, 0.33], [-0.12, 0.05, 0.60, -0.25]])
    x = np.array([0.8, -0.3, 0.5, 1.1])
    y = W @ x
    s_in = np.abs(x).max() / 127
    xq = np.round(x / s_in).astype(np.int64)
    Weff = W * s_in
    s_w = np.abs(Weff).max(1) / 127
    Wq = np.clip(np.round(Weff / s_w[:, None]), -127, 127).astype(np.int64)
    acc = Wq @ xq
    s_out = np.abs(y).max() / 127
    mm = [quant.qmul(s_w[k] / s_out) for k in range(2)]
    m0 = np.array([a for a, _ in mm])
    sh = np.array([b for _, b in mm])
    out = quant.requant(acc, m0, sh, 8)
    write("ex_gemv", rf"""
\[
W = {bmat(W)},\quad x = {bvec(x, 1)},\quad y = Wx = {bvec(y, 4)}
\]
\[
s_x = {m(s_in, 5)},\qquad x_q = {rvec(xq)}^{{\!\top}}
\]
\[
W' = W s_x,\ \ s_{{w,k}} = \frac{{\max_i|W'_{{ki}}|}}{{127}},\ \ W_q = {bmat(Wq)}
\]
\[
\text{{INT32 birikim: }} a = W_q x_q = {bvec(acc)},\qquad s_y = \frac{{\max|y|}}{{127}} = {m(s_out, 5)}
\]
\[
\frac{{s_{{w,k}}}}{{s_y}} \approx m_{{0,k}}\,2^{{-\mathit{{sh}}_k}}:\ \
(m_0,\mathit{{sh}}) = ({m0[0]}, {sh[0]}),\ ({m0[1]}, {sh[1]})
\]
\[
y_q = \Bigl\lfloor \frac{{a\,m_0 + 2^{{\mathit{{sh}}-1}}}}{{2^{{\mathit{{sh}}}}}} \Bigr\rfloor = {bvec(out)},\qquad s_y\,y_q = {bvec(out * s_out, 4)} .
\]""")


def ex_qmul():
    mval = 0.0123
    m0, sh = quant.qmul(mval)
    macro("qmulM", m(mval, 4))
    macro("qmulMzero", str(m0))
    macro("qmulSh", str(sh))
    macro("qmulBack", comma(f"{m0 / 2 ** sh:.9f}"))
    macro("qmulRelErr", sci(abs(m0 / 2 ** sh - mval) / mval, 1))


def ex_int_softmax():
    q = np.array([40, -20])
    K = np.array([[30, 10], [-10, 50], [60, -5]])
    Vv = np.array([[20, -40], [100, 0], [-30, 70]])
    s_q = s_k = 0.05
    cexp, fexp = quant.qmul(s_q * s_k * 1.0 * math.log2(math.e))
    o = dict(nh=1, nkv=1, dh=2, FEXP=fexp, CEXP=cexp)
    y = quant.attn_int(q, K, Vv, o)
    s = K @ q
    mx = s.max()
    u = (mx - s) * cexp
    n_ = u >> fexp
    kk = (u >> (fexp - 8)) & 0xFF
    e = np.where(n_ > 15, 0, quant.EXP_LUT[kk] >> np.minimum(n_, 15))
    sf = s * s_q * s_k
    w = np.exp(sf - sf.max())
    w /= w.sum()
    yf = w @ Vv
    write("ex_int_softmax", rf"""
\[
q = {rvec(q)},\quad K = {bmat(K)},\quad V = {bmat(Vv)},\quad s_q = s_k = {m(s_q, 2)}
\]
\[
\text{{tamsayı skorlar }} \sigma = Kq = {rvec(s)},\qquad \max = {mx}
\]
\[
(C_{{\exp}}, F) = \texttt{{qmul}}\bigl(s_q s_k \log_2 e\bigr) = ({cexp}, {fexp})
\]
\[
u = (\max-\sigma)\,C_{{\exp}} = {rvec(u)}
\]
\[
n = u \gg F = {rvec(n_)},\qquad
k = (u \gg (F-8))\,\&\,255 = {rvec(kk)}
\]
\[
e = \texttt{{EXP\_LUT}}[k] \gg n = {rvec(e)}\ \ (2^{{15}} = 1{{,}}0)
\]
\[
\textstyle\sum e = {int(e.sum())},\qquad R = \lfloor 2^{{32}}/\sum e\rfloor = {(1 << 32) // int(e.sum())}
\]
\[
y = \operatorname{{sat}}_8\!\Bigl(\bigl\lfloor \tfrac{{(eV)\,R + 2^{{31}}}}{{2^{{32}}}}\bigr\rfloor\Bigr) = {rvec(y)}
\]
\[
\text{{float: }} w = {rvec(w, 4)},\ \ wV = {rvec(yf, 2)} .
\]""")
    lut_x = np.arange(256) / 256
    err = np.abs(quant.EXP_LUT / 2 ** 15 - 2.0 ** (-lut_x)) / 2.0 ** (-lut_x)
    macro("expLutMaxRelErr", sci(err.max(), 1))


def ex_int_norm():
    FR = 10
    sx = 2.0 ** -FR
    x = np.array([1.0, -2.0, 3.0, 0.5])
    xi = np.round(x / sx).astype(np.int64)
    n, eps = 4, 1e-5
    zf = int(math.floor(math.log2(127.0 / math.sqrt(n))))
    o = dict(kind="rms", n=n, E=max(1, int(round(n * eps / sx ** 2))), K=int(round(math.sqrt(n) * 2 ** quant.NORM_P)),
             shift=quant.NORM_P - zf, bits=8)
    out = quant.norm_int(xi, o)
    ref = x / math.sqrt((x ** 2).mean() + eps) * 2 ** zf
    Q = int((xi ** 2).sum() + o["E"])
    write("ex_int_norm", rf"""
\[
x_{{\text{{int16}}}} = x\cdot 2^{{{FR}}} = {rvec(xi)}
\]
\[
Q = \textstyle\sum x_i^2 + E = {thou(Q)}\ (E = {o['E']}),\quad
\lfloor\sqrt{{Q}}\rfloor = {math.isqrt(Q)}
\]
\[
\text{{çıkış ölçeği }} 2^{{-{zf}}}:\quad y = \operatorname{{sat}}_8\!\Bigl(\bigl\lfloor x_i\cdot\tfrac{{K}}{{\sqrt Q}}\cdot 2^{{-{o['shift']}}}\bigr\rceil\Bigr) = {rvec(out)}
\]
\[
\text{{float: }} \hat x\cdot 2^{{{zf}}} = {rvec(ref, 2)} .
\]""")
    macro("normK", thou(o["K"]))


def ex_gru_int():
    HS = np.array([50, -90, 120])
    z = np.array([64, 10, 127])
    hb = np.array([-100, 30, 127])
    new = quant.sat(HS + ((z * (hb - HS) + 64) >> 7), 8)
    fl = (1 - z / 128) * HS / 128 + z / 128 * hb / 128
    write("ex_gru_int", rf"""
\[
h = {rvec(HS)},\ z = {rvec(z)},\ \bar h = {rvec(hb)}\ \ (\text{{Q0.7: }}1 \equiv 128)
\]
\[
h' = \operatorname{{sat}}_8\!\Bigl(h + \bigl\lfloor\tfrac{{z(\bar h-h)+64}}{{128}}\bigr\rfloor\Bigr) = {rvec(new)}
\]
\[
h'/128 = {rvec(new / 128, 4)}
\]
\[
\text{{float: }} (1-z)h+z\bar h = {rvec(fl, 4)}
\]""")


# ============================================================================= 8. donanım: çevrim modeli, kaynaklar, program
def cycle_model():
    memdir = os.path.join(ROOT, "mem", "decision", "lm_s0")
    prog, P = perf_model.program(memdir)
    W = MODEL["band_window_per_layer"]
    natt = [o for o in prog if o["op"] == "ATTN"]

    def total(t):
        c = perf_model.cycles(prog, P, t)
        corr = sum(o["n0"] * 2 * ((t + 1) - min(t + 1, W)) for o in natt)   # bant: en çok W anahtar
        c["ATTN"] -= corr
        return sum(c.values()), c

    gprog, gP = perf_model.program(os.path.join(ROOT, "mem", "decision", "gru_s0"))
    gtot = lambda t: sum(perf_model.cycles(gprog, gP, t).values())
    rep = open(os.path.join(ROOT, "docs", "decision", "proje1_raporu.md")).read()
    meas = {}
    for nm in ("lm_s0", "gru_s0"):
        mt = re.search(rf"\[{nm}\] RESULT {nm} steps \d+ bad_steps 0 errors 0 avg_cycles \d+ min_cycles (\d+) max_cycles (\d+)", rep)
        md = re.search(rf"\[{nm}\] RESULT decision_top policy 0 scenarios 24 steps \d+ errors 0 dec_cycles min (\d+) max (\d+)", rep)
        meas[nm] = tuple(map(int, mt.groups())) + tuple(map(int, md.groups()))
    lm_min, lm_max = total(0)[0], total(240)[0]
    assert (lm_min, lm_max) == meas["lm_s0"][:2], (lm_min, lm_max, meas)
    g_min, g_max = gtot(5), gtot(0)
    assert (g_min, g_max) == meas["gru_s0"][:2], (g_min, g_max, meas)
    # karar = V I T MODE (4 token) + 10 çevrim el sıkışma
    dec_lm_max = 4 * lm_max + 10
    dec_lm_min = sum(total(t)[0] for t in range(1, 5)) + 10
    dec_g = 4 * g_min + 10
    assert (dec_lm_min, dec_lm_max) == meas["lm_s0"][2:], (dec_lm_min, dec_lm_max)
    assert (dec_g, dec_g) == meas["gru_s0"][2:]
    _, br = total(240)
    order = ["GEMV", "ATTN", "NORM", "MUL", "ROPE", "FETCH", "EMB16", "KVSTORE", "IO"]
    lines = []
    for k in order:
        if br.get(k):
            lines.append(rf"\texttt{{{k}}} & ${thou(br[k])}$ & ${m(100 * br[k] / lm_max, 1)}$ \\")
    lines.append(rf"\midrule toplam & ${thou(lm_max)}$ & $100$ \\")
    write("tab_cycles", "\n".join(lines))
    macro("cycTokMin", thou(lm_min))
    macro("cycTokMax", thou(lm_max))
    macro("cycGruTok", thou(g_min))
    macro("cycGruTokMax", thou(g_max))
    macro("cycDecMin", thou(dec_lm_min))
    macro("cycDecMax", thou(dec_lm_max))
    macro("cycDecGru", thou(dec_g))
    macro("msDecMax", m(dec_lm_max / 25e3, 2))
    macro("msDecGru", m(dec_g / 25e3, 2))
    macro("cycGemv", thou(br["GEMV"]))
    macro("cycAttn", thou(br["ATTN"]))
    macro("cycGemvPct", m(100 * br["GEMV"] / lm_max, 0))
    dims = load_json("mem", "decision", "lm_s0", "dims.json")
    macro("lmWdepth", thou(dims["W_DEPTH"]))
    macro("lmInstr", str(dims["N_INSTR"]))
    macro("lmPrm", thou(dims["PRM_DEPTH"]))
    macro("lmTab", thou(dims["TAB_DEPTH"]))
    macro("engP", str(P))
    # şekil: token başına çevrim (1000 tokenlık akış; bantsız sürüm T = 256'da durur)
    T_ENG = dims["T"]
    ts = np.arange(1000)
    lm_curve = [total(t)[0] for t in ts]
    fig, ax = plt.subplots(figsize=(W_FULL, 2.2))
    ax.plot(ts, lm_curve, color=BLUE, label="LM (bant W = 64, halka KV)")
    nob = [sum(perf_model.cycles(prog, P, t).values()) for t in range(241)]
    ax.plot(np.arange(T_ENG), [sum(perf_model.cycles(prog, P, t).values()) for t in range(T_ENG)], color=BLUE, ls="--",
            lw=1.1, label=f"LM, bant olmasaydı (T = {T_ENG}'da durur)")
    ax.plot(ts, [gtot(t) for t in ts], color=ORANGE, label="GRU")
    ax.axvline(63, color=MUTED, lw=0.8, ls=":")
    ax.axvline(T_ENG, color=MUTED, lw=0.8, ls=":")
    ax.text(70, 2700, "t = 63:\nbant doldu", color=MUTED, fontsize=7.5)
    ax.text(T_ENG + 8, 900, f"t = {T_ENG}: konum başa sarar,\nKV halkası yazılmaya devam eder", color=MUTED, fontsize=7.5)
    ax.set_xlabel("akıştaki token konumu t")
    ax.set_ylabel("çevrim / token")
    ax.set_ylim(0, 14500)
    ax.legend(loc="upper right")
    save(fig, "fig_cycles")
    macro("cycNoBandMax", thou(nob[-1]))
    # Proje II S4: 1000 tokenlık akış, Python = C = RTL (+ decision_top sürekli senaryolar)
    # kaynak: docs/decision/sonuclar/long_stream.json (scripts/dec_long.sh, make dec-long)
    ls_path = os.path.join(ROOT, "docs", "decision", "sonuclar", "long_stream.json")
    if not os.path.exists(ls_path):
        print("UYARI: long_stream.json yok (make dec-long); akış sonucu makroları '?'")
        for k in ("streamSteps", "streamCycMin", "streamCycMax", "streamCycAvg", "streamTopScen", "streamTopSteps",
                  "streamTopTok"):
            macro(k, "?")
    else:
        lsj = json.load(open(ls_path))
        assert lsj["all_bit_exact"]
        r = lsj["models"]["lm_s0"]
        st, mn, mx, avg = r["RTL"]["steps"], r["RTL"]["min_cycles"], r["RTL"]["max_cycles"], r["RTL"]["avg_cycles"]
        assert r["RTL"]["errors"] == 0 and r["C"]["errors"] == 0 and r["tokens"] == st
        model_c = lm_curve[:st]
        assert (mn, mx) == (min(model_c), max(model_c)), (mn, mx)
        assert abs(avg - sum(model_c) / st) < 1, (avg, sum(model_c) / st)
        assert st > T_ENG
        macro("streamSteps", thou(st))
        macro("streamCycMin", thou(mn))
        macro("streamCycMax", thou(mx))
        macro("streamCycAvg", thou(avg))
        top = r["TOP"]
        assert top["errors"] == 0
        macro("streamTopScen", str(top["scenarios"]))
        macro("streamTopSteps", str(top["steps"] // top["scenarios"]))
        macro("streamTopTok", thou(1 + 5 * (top["steps"] // top["scenarios"])))
    macro("engT", str(T_ENG))
    # mikro program listesi
    words = [int(x, 16) for x in open(os.path.join(memdir, "prog.mem")).read().split()]
    MODE_N = {0: "o8", 1: "radd", 2: "lut", 3: "logit"}
    BUF_N = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E", 5: "F", 6: "G", 7: "Q", 8: "K", 9: "Vb", 10: "HS", 14: "R", 15: "L"}
    fld = perf_model.field
    lines = []
    for pc, w in enumerate(words):
        op = perf_model.NAMES[fld(w, 0, 8)]
        if op == "END":
            lines.append(rf"{pc} & \texttt{{END}} & & & \\")
            break
        n0, n1, n2, n3 = (fld(w, 32 + 16 * k, 16) for k in range(4))
        mode, aux, e32 = fld(w, 20, 4), fld(w, 24, 8), fld(w, 224, 32)
        src, dst = BUF_N.get(fld(w, 12, 4), "?"), BUF_N.get(fld(w, 8, 4), "?")
        if op == "GEMV":
            desc = f"{n0}→{n3}, mod {MODE_N[mode]}"
            io = f"{src}→{dst if mode != 1 else 'R+='}" if mode != 3 else f"{src}→L"
        elif op == "NORM":
            desc, io = f"RMS, n={n0}", f"R→{dst}"
        elif op == "ROPE":
            desc, io = f"{n0} kafa × {n1}", f"{dst}"
        elif op == "KVSTORE":
            desc, io = f"katman {aux}, {n0} bayt", "K,Vb→KV"
        elif op == "ATTN":
            desc, io = f"katman {aux}, {n0} kafa/{n1} kv, bant {e32}", f"{src}→{dst}"
        elif op == "MUL":
            desc, io = f"{n0} eleman", f"F⊙G→{dst}"
        elif op == "EMB16":
            desc, io = f"tablo satırı, {n0}", "→R"
        else:
            desc, io = "", ""
        io = io.replace("→", "}$\\to$\\texttt{").replace("⊙", "}$\\odot$\\texttt{")
        desc = desc.replace("→", "$\\to$").replace("×", "$\\times$")
        lines.append(rf"{pc} & \texttt{{{op}}} & \texttt{{{io}}} & {desc} & ${thou(perf_model.cycles([dict(op=op, mode=mode, n0=n0, n1=n1, n2=n2, n3=n3)], P, 240).get(op, 0) - (n0 * 2 * (241 - W) if op == 'ATTN' else 0))}$ \\")
    write("tab_program", "\n".join(lines))


def hw_tables():
    hw = load_json("model", "decision", "hw.json")
    fr = load_json("docs", "decision", "sonuclar", "ablation_summary.json")["frozen"]
    gru = "gru_s0" if fr["gru"] == "v1" else f"gru_{fr['gru']}_s0"          # donmuş küme (M3)
    gtex = gru.replace("_", "\\_")
    rows = [("guard", "guard (tek başına)"), ("rule", "kural + guard tepesi"), ("fsm", "FSM + guard tepesi"),
            (gru, f"GRU motoru (\\texttt{{{gtex}}})"), ("lm_s0", "LM motoru (\\texttt{lm\\_s0})")]
    lines = []
    for k, lab in rows:
        y = hw[k]["yosys"]
        bram = y["bram"]
        lines.append(f"{lab} & ${thou(y['lut'])}$ & ${thou(y['ff'])}$ & ${m(float(bram), 1)}$ & ${y['dsp']}$ \\\\")
    write("tab_hw_yosys", "\n".join(lines))
    lines = []
    for k, lab in (("lm_s0_lm", "LM kartı"), (f"{gru}_gru", "GRU kartı"), ("lm_s0_rule", "kural kartı"),
                   ("lm_s0_fsm", "FSM kartı")):
        p = hw[k]["pnr"]
        ns = hw[k]["netlist_sim"]
        u = p["utilization"]
        ram = u.get("RAMB36E1_RAMB36E1", "0/135").split("/")[0]
        r18 = u.get("RAMB18E1_RAMB18E1", "0/270").split("/")[0]
        lines.append(f"{lab} & ${p['clock_mhz']}$ & ${m(p['fmax_mhz'], 1)}$ & ${thou(u['SLICE_LUTX'].split('/')[0])}$ & "
                     f"${thou(u['SLICE_FFX'].split('/')[0])}$ & ${ram}+{r18}/2$ & ${ns['matched']}/{ns['scenarios']}$ \\\\")
    write("tab_hw_pnr", "\n".join(lines))
    p = hw["lm_s0_lm"]["pnr"]
    macro("fmaxLm", m(p["fmax_mhz"], 1))
    macro("lutLmBoard", thou(p["utilization"]["SLICE_LUTX"].split("/")[0]))
    macro("lutLmYosys", thou(hw["lm_s0"]["yosys"]["lut"]))
    macro("lutBelsTotal", thou(p["utilization"]["SLICE_LUTX"].split("/")[1]))
    macro("ffTotal", thou(p["utilization"]["SLICE_FFX"].split("/")[1]))
    macro("ramTotal", p["utilization"]["RAMB36E1_RAMB36E1"].split("/")[1])
    macro("sliceTotal", thou(p["utilization"]["CARRY4"].split("/")[1]))
    macro("netlistCycLm", thou(hw["lm_s0_lm"]["netlist_sim"]["cycles"]))
    macro("netlistSimHours", m(hw["lm_s0_lm"]["netlist_sim"]["seconds"]["sim"] / 3600, 1))


def project2_macros():
    """Proje II S6–S8 sonuçları (yumuşak çekirdek, sabit noktalı tesis, kapalı döngü RTL, diferansiyel doğrulama).
    kaynaklar: model/decision/softcore.json, docs/decision/sonuclar/{sim_fx,closed_loop_rtl,diffverify}.json,
    docs/decision/sonuclar/ablation_summary.json (donmuş küme)"""
    fr = load_json("docs", "decision", "sonuclar", "ablation_summary.json")["frozen"]
    gru = "gru_s0" if fr["gru"] == "v1" else f"gru_{fr['gru']}_s0"
    sc = load_json("model", "decision", "softcore.json")
    assert sc["all_bit_exact"]
    runs = sc["runs"]
    gkey = f"gru_{gru}_irq1" if f"gru_{gru}_irq1" in runs else "gru_gru_s0_irq1"
    macro("scGruName", gkey[4:-5].replace("_", "\\_"))
    for k, key in (("Rule", "rule_irq1"), ("Fsm", "fsm_irq1"), ("Gru", gkey), ("Lm", "lm_lm_s0_irq1")):
        r = runs[key]
        assert r["errors"] == 0
        macro(f"sc{k}Cyc", thou(r["dec_cycles"]["max"]))
        macro(f"sc{k}Ms", m(r["latency_ms"]["25MHz"]["max"], 1 if r["latency_ms"]["25MHz"]["max"] < 10 else 0))
    macro("scLmCpi", m(runs["lm_lm_s0_irq1"]["cpi"], 2))
    rtl = sc["rtl"]
    macro("scLmRatio", thou(round(runs["lm_lm_s0_irq1"]["dec_cycles"]["max"] / rtl["lm"]["max"])))
    fx = load_json("docs", "decision", "sonuclar", "sim_fx.json")
    macro("fxVAgree", m(100 * fx["replay"]["v"]["identical"], 2))
    macro("fxTAgree", m(100 * fx["replay"]["t"]["identical"], 2))
    macro("fxMaxCode", str(max(fx["replay"][c]["max_abs"] for c in "vit")))
    macro("fxSameEp", m(100 * min(v["identical_episodes"] for v in fx["closed_loop"].values()), 0))
    macro("fxEpisodes", thou(fx["n"]))
    clp = os.path.join(ROOT, "docs", "decision", "sonuclar", "closed_loop_rtl.json")
    if os.path.exists(clp):
        cl = json.load(open(clp))
        macro("clRtlPol", str(len(cl)))
        macro("clRtlErr", str(sum(r["errors"] for r in cl.values())))
        macro("clRtlSteps", thou(next(iter(cl.values()))["steps"]))
    else:
        print("UYARI: closed_loop_rtl.json yok (scripts/dec_hw_all.sh); kapalı döngü makroları '?'")
        for k in ("clRtlPol", "clRtlErr", "clRtlSteps"):
            macro(k, "?")
    dv = load_json("docs", "decision", "sonuclar", "diffverify.json")
    assert dv["all_bit_exact"] and dv["unexplained_mismatches"] == 0
    r0 = next(iter(dv["models"].values()))
    macro("dvModels", str(len(dv["models"])))
    macro("dvTokens", thou(r0["tokens"]))
    macro("dvLogits", thou(r0["logits"]))


def fig_exp_lut():
    x = np.linspace(0, 6, 3000)
    u = np.floor(x * 256).astype(int)
    n = u >> 8
    k = u & 255
    approx = np.where(n > 15, 0, quant.EXP_LUT[k] >> np.minimum(n, 15)) / 2 ** 15
    exact = 2.0 ** (-x)
    fig, axs = plt.subplots(1, 2, figsize=(W_FULL, 2.0))
    axs[0].plot(x, exact, color=MUTED, lw=2.4, label="$2^{-x}$")
    axs[0].plot(x, approx, color=BLUE, lw=1.0, label="LUT ≫ n")
    axs[0].legend()
    axs[0].set_xlabel("x")
    axs[1].plot(x, 100 * (approx - exact) / exact, color=BLUE, lw=0.6)
    axs[1].axhline(100 * (2 ** (1 / 256) - 1), color=MUTED, lw=0.8, ls="--")
    axs[1].set_xlabel("x")
    axs[1].set_ylabel("göreli hata (%)")
    save(fig, "fig_exp_lut")


def main():
    ex_embedding()
    ex_softmax()
    ex_bigram()
    ex_rnn_step()
    ex_vanishing_scalar()
    fig_vanishing()
    fig_activations()
    ex_gru_step()
    param_tables()
    ex_attention()
    ex_masks()
    ex_rope()
    fig_rope()
    fig_masks()
    ex_rmsnorm()
    ex_swiglu()
    seq, y, acc, meta = val_data()
    ex_tokens(seq, meta)
    fig_influence(seq, meta)
    fig_attention_maps(seq, acc, meta)
    fig_training()
    fig_val_results()
    int8_tables()
    ex_quant()
    ex_gemv()
    ex_qmul()
    ex_int_softmax()
    ex_int_norm()
    ex_gru_int()
    cycle_model()
    hw_tables()
    project2_macros()
    fig_exp_lut()
    macro("vocabSize", str(V_SIZE))
    macro("bandW", str(MODEL["band_window_per_layer"]))
    macro("ctxEff", str(MODEL["context_effective_tokens"]))
    macro("ropeP", str(MODEL["rope"]["period"]))
    macro("ropeM", ", ".join(map(str, MODEL["rope"]["m"])))
    macro("engineT", str(MODEL["engine_T"]))
    with open(os.path.join(GEN, "sayilar.tex"), "w") as f:
        f.write("% figs.py tarafından üretildi; elle düzenlemeyin\n")
        for k in sorted(MACROS):
            f.write(f"\\newcommand{{\\{k}}}{{{MACROS[k]}}}\n")
    print(f"{len(MACROS)} makro, {len(os.listdir(GEN))} dosya -> {GEN}")


if __name__ == "__main__":
    main()
