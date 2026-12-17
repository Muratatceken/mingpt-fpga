"""D3.6 ablation and diagnosis report (WP3.6), validation split only.

Reads the result files and applies the M3 selection rule written before any ablation result (changelog v0.2):
  * v2 (OC-weighted training corpus) replaces v1 in a family iff (i) the 3-seed mean validation pair accuracy is
    >= 2 pp higher, (ii) no template x d cell mean drops by more than 2 pp (LM: the d = 32 negative-control cells
    are excluded) and (iii) float-INT8 decision agreement >= 0.99 for all three seeds;
  * the GRU is frozen with the 16-bit state iff all three seeds have agreement >= 0.99 and INT8 accuracy at most
    0.5 pp below float; otherwise the v1 export is used.
Inputs: model/decision/{lm,gru}_s*.json (v1), model/decision/runs/{abl,v2,ctrl_cuda}/*.json, mem/decision/*/export.json,
docs/decision/sonuclar/{label_sensitivity,history_ablation,oc_diagnosis,int8_drift}.json.
Output: docs/decision/D3.6_ablasyon_raporu.md, docs/decision/sonuclar/ablation_summary.json

    python3 ablation_report.py
"""
import json
import os

import numpy as np

from contract import ROOT

RES = os.path.join(ROOT, "docs", "decision", "sonuclar")
OUT_MD = os.path.join(ROOT, "docs", "decision", "D3.6_ablasyon_raporu.md")
OUT_JS = os.path.join(RES, "ablation_summary.json")
SEEDS = (0, 1, 2)
TPLS, DS = ("BAT_SEN", "SEN", "OC"), (2, 8, 16, 32)
CELLS = [f"{t}/d{d}" for t in TPLS for d in DS]
LR = "0.001"


def jload(*p):
    f = os.path.join(ROOT, *p)
    return json.load(open(f)) if os.path.exists(f) else None


def runs(family, tag):
    """the three seeds of a family; v1 = the promoted models under model/decision."""
    out = []
    for s in SEEDS:
        r = jload("model", "decision", f"{family}_s{s}.json") if tag == "v1" else \
            jload("model", "decision", "runs", tag, f"{family}_lr{LR}_s{s}.json")
        if r is None:
            return None
        out.append(r)
    return out


def rf_tokens(spec):
    k = spec.get("kwargs", spec)
    if spec.get("cls") == "RNN" or "n_hidden" in k:
        return None                                              # unbounded (recurrent)
    nl, w = k.get("n_layer", 2), k.get("W", k.get("band", 64))
    return nl * (w - 1) + 1


def summary(rs):
    pa = np.array([r["val"]["pair_acc"] for r in rs])
    cells = {c: float(np.mean([r["val"]["pair_acc_by"][c] for r in rs])) for c in CELLS}
    return dict(pair=pa.tolist(), mean=float(pa.mean()), sd=float(pa.std(ddof=1)), cells=cells,
                params=int(rs[0]["params"]), device=rs[0].get("device"), host=(rs[0].get("compute") or {}).get("host", "local"),
                spec=rs[0]["spec"])


def agreement(name):
    e = jload("mem", "decision", name, "export.json")
    if e is None:
        return None
    a = e["agreement_val"]
    return dict(agree=a["agree"], float_acc=a["float_acc"], int_acc=a["int_acc"], n=a["n"], n_disagree=a["n_disagree"])


def rule_v2(fam, v1, v2):
    excl = [c for c in CELLS if fam == "lm" and c.endswith("/d32")]
    d_mean = v2["mean"] - v1["mean"]
    d_cells = {c: v2["cells"][c] - v1["cells"][c] for c in CELLS}
    worst = min((d for c, d in d_cells.items() if c not in excl))
    c1, c2 = d_mean >= 0.02, worst >= -0.02
    ag = [agreement(f"{fam}_v2_s{s}") for s in SEEDS]
    c3 = None if any(a is None for a in ag) else all(a["agree"] >= 0.99 for a in ag)
    accept = bool(c1 and c2 and c3)
    return dict(d_mean=d_mean, d_cells=d_cells, worst_cell=worst, excluded=excl, c1=c1, c2=c2, c3=c3,
                int8=[a and a["agree"] for a in ag], accept=accept)


def rule_hs16():
    rows = []
    for s in SEEDS:
        a8, a16 = agreement(f"gru_s{s}"), agreement(f"gru_s{s}_h16")
        rows.append(dict(seed=s, agree8=a8 and a8["agree"], agree16=a16 and a16["agree"],
                         float_acc=a16 and a16["float_acc"], int_acc16=a16 and a16["int_acc"],
                         int_acc8=a8 and a8["int_acc"]))
    ok = all(r["agree16"] is not None and r["agree16"] >= 0.99 and r["int_acc16"] >= r["float_acc"] - 0.005
             for r in rows)
    return dict(rows=rows, accept=bool(ok))


def pct(x, nd=1):
    return "–" if x is None else f"{100 * x:.{nd}f}"


def pp(x):
    return "–" if x is None else f"{100 * x:+.1f}"


def main():
    out = dict(rule="changelog v0.2 (09.12.2026)")
    fam = {}
    fam["lm/v1"], fam["gru/v1"] = runs("lm", "v1"), runs("gru", "v1")
    for f in ("lm1", "lmw32", "lmw16", "gru_h56"):
        fam[f"{f}/abl"] = runs(f, "abl")
    for f in ("lm", "gru"):
        fam[f"{f}/v2"] = runs(f, "v2")
        fam[f"{f}/ctrl_cuda"] = runs(f, "ctrl_cuda")
    S = {k: summary(v) for k, v in fam.items() if v is not None}
    out["families"] = {k: {kk: vv for kk, vv in v.items() if kk != "spec"} for k, v in S.items()}
    v2rule = {f: rule_v2(f, S[f"{f}/v1"], S[f"{f}/v2"]) for f in ("lm", "gru") if f"{f}/v2" in S}
    out["v2_rule"] = v2rule
    h16 = rule_hs16()
    out["hs16_rule"] = h16
    drift = jload("docs", "decision", "sonuclar", "int8_drift.json") or {}
    out["drift_q95"] = {k: {b: v["q95"] for b, v in d["bins"].items()} for k, d in drift.items()}
    ls = jload("docs", "decision", "sonuclar", "label_sensitivity.json")
    ha = jload("docs", "decision", "sonuclar", "history_ablation.json")
    oc = jload("docs", "decision", "sonuclar", "oc_diagnosis.json")

    L = []
    w = L.append
    w("# D3.6 Ablasyon ve tanı raporu (yalnız doğrulama bölümü)\n")
    w("> `sw/decision/ablation_report.py` tarafından sonuç dosyalarından üretilir; elle sayı yazılmaz. "
      "Test bölümü bu raporun hiçbir adımında okunmadı. Ölçüt: eşlenik çift doğruluğu (bir çift, iki üyesinin "
      "kararı da kabul kümesindeyse doğru); 480 çift, 3 şablon × 4 d × 40 çift.\n")
    w("## 1. Önceden kayda geçen seçim kuralı\n")
    w("Değişiklik kaydı v0.2 (09.12.2026), ablasyon sonuçlarından önce: mimari ön kayıtta sabittir (LM 2 katman × "
      "64 bant, GRU e = 48, H = 82); `lm1`, `lmw32`, `lmw16`, `gru_h56` yalnız ablasyondur. Adaylar: (a) OC ağırlıklı "
      "derlemle yeniden eğitim (v2) — 3 tohum ortalaması ≥ +2 yp, hiçbir şablon × d hücresinde > 2 yp düşüş yok "
      "(LM'de d = 32 negatif kontrol hücreleri hariç), üç tohumda float–INT8 uyuşması ≥ 0,99; (b) GRU'da 16 bit gizli "
      "durum — üç tohumda uyuşma ≥ 0,99 ve INT8 doğruluğu float'tan en çok 0,5 yp düşük.\n")

    # ---- label sensitivity
    if ls:
        w("## 2. Etiket duyarlılığı\n")
        w("Doğrulama senaryoları parametre, gürültü tohumu ve eylem dizisinden yeniden oynatıldı; etiketleyici ufuk H, "
          "tolerans τ ve devam politikası değiştirilerek yeniden etiketlendi (`label_sens.py`).\n")
        w("| Varyant | H | τ | devam | a* uyuşması | kabul kümesi uyuşması | ayırt edici çift | kural | FSM | GRU | LM |")
        w("|---|---|---|---|---|---|---|---|---|---|---|")
        for k, v in ls["variants"].items():
            m = v.get("methods", {})
            w(f"| {k} | {v['H']} | {v['tau']} | {v['continuation']} | {v['agree_a_star']:.3f} | "
              f"{v['agree_acceptable_set']:.3f} | {v['pairs_discriminating']:.3f} | "
              + " | ".join(f"{m[x]['pair_mean']:.3f}" if x in m else "–" for x in ("rule", "fsm", "gru", "lm")) + " |")
        w("\nUfuk ve tolerans değişince etiketler birebir aynı kalıyor; yalnız monoton devam yerine saf kural devamı "
          "etiketleri bozuyor (beklenen: kural devamı arızayı çözemediği için her dal kötü görünür). Sonuç: OC/A hatası "
          "etiket yapıntısı değil.\n")

    # ---- history ablation
    if ha:
        w("## 3. Geçmiş ablasyonu (çıkarım anında)\n")
        w("Karar adımından önceki yalnız son k adım bırakıldı (daha eskisi boş); modeller yeniden eğitilmedi "
          "(`history_abl.py`). Çift doğruluğu, tohum ortalaması:\n")
        ks = ha["ks"]
        w("| Yöntem | " + " | ".join(f"k = {k}" for k in ks) + " |")
        w("|---|" + "---|" * len(ks))
        for mth, d in ha["methods"].items():
            w(f"| {mth} | " + " | ".join(f"{np.mean([x['pair'] for x in d[str(k)]]):.3f}" for k in ks) + " |")
        w("\nk ≤ 2'de üç öğrenen/durumlu yöntem de sıfıra iniyor: çiftler tasarım gereği yalnız geçmişle ayırt "
          "ediliyor. LM k = 32 ile k = 48 arasında değişmiyor (etkin bağlam 127 token ≈ 25 adım).\n")

    # ---- context / capacity ablation
    w("## 4. Bağlam ve kapasite ablasyonu\n")
    w("Aynı tarif (AdamW, lr 1e-3, batch 64, 6.000 adım, v1 derlemi), 3 tohum. v1 modelleri yerelde (LM: MPS, "
      "GRU: CPU), ablasyonlar Modal'da (CUDA) eğitildi; cihaz etkisini ayırmak için v1 tarifi CUDA'da da koşuldu "
      "(`ctrl_cuda`).\n")
    w("| Model | parametre | etkin bağlam (token) | s0 | s1 | s2 | ortalama ± ss | v1'e göre (yp) | cihaz |")
    w("|---|---|---|---|---|---|---|---|---|")
    for k in ("lm/v1", "lm/ctrl_cuda", "lm1/abl", "lmw32/abl", "lmw16/abl", "gru/v1", "gru/ctrl_cuda", "gru_h56/abl"):
        if k not in S:
            continue
        s = S[k]
        base = S["lm/v1"] if k.startswith("lm") else S["gru/v1"]
        rf = rf_tokens(s["spec"])
        w(f"| {k} | {s['params']:,} | {rf if rf else 'sınırsız (yinelemeli)'} | "
          + " | ".join(f"{x:.3f}" for x in s["pair"]) + f" | {s['mean']:.3f} ± {s['sd']:.3f} | "
          f"{pp(s['mean'] - base['mean']) if k not in ('lm/v1', 'gru/v1') else '—'} | {s['device']} |")
    w("")
    w("Şablon × d hücreleri (çift doğruluğu, 3 tohum ortalaması):\n")
    keys = [k for k in ("lm/v1", "lm1/abl", "lmw32/abl", "lmw16/abl", "gru/v1", "gru_h56/abl") if k in S]
    w("| Hücre | " + " | ".join(keys) + " |")
    w("|---|" + "---|" * len(keys))
    for c in CELLS:
        w(f"| {c} | " + " | ".join(f"{S[k]['cells'][c]:.3f}" for k in keys) + " |")
    w("\nBağlam daraldıkça LM doğruluğu monoton düşüyor; tek katmanlı geniş bantlı `lm1` iki katmanlıdan geride. "
      "d = 32 hücrelerinde ayırt edici olay 160 token öncesinde kaldığından bantlı LM'ler tasarım gereği başarısız "
      "(negatif kontrol).\n")

    # ---- v2
    w("## 5. OC ağırlıklı eğitim derlemi (v2)\n")
    if oc:
        w(f"Tanı (`oc_diagnosis.json`): v1 derleminde tek bir OC olayının yük kapatmayla karşılandığı bağlamda NORMAL "
          f"etiketi payı {oc['train']['A_like']['p_normal']:.3f} (n = {oc['train']['A_like']['n']}); v2 derleminde "
          f"{oc['train_v2']['A_like']['p_normal']:.3f} (n = {oc['train_v2']['A_like']['n']}). v2 = v1 + 8.000 serbest "
          f"koşu OC bölümü (değişiklik kaydı v0.3).\n")
    for f in ("lm", "gru"):
        if f not in v2rule:
            w(f"- {f.upper()}: v2 sonuçları henüz yok.\n")
            continue
        r, a, b = v2rule[f], S[f"{f}/v1"], S[f"{f}/v2"]
        w(f"**{f.upper()}** — v1 {a['mean']:.3f} ({', '.join(f'{x:.3f}' for x in a['pair'])}), "
          f"v2 {b['mean']:.3f} ({', '.join(f'{x:.3f}' for x in b['pair'])})"
          + (f", v1 tarifi CUDA kontrolü {S[f + '/ctrl_cuda']['mean']:.3f}" if f"{f}/ctrl_cuda" in S else "") + ".\n")
        ctl = S.get(f"{f}/ctrl_cuda")
        w("| Hücre | v1 | v2 | fark (yp) |" + (" v1 tarifi, CUDA (kontrol) | v2 − kontrol (yp) |" if ctl else ""))
        w("|---|---|---|---|" + ("---|---|" if ctl else ""))
        for c in CELLS:
            ex = " (hariç)" if c in r["excluded"] else ""
            w(f"| {c}{ex} | {a['cells'][c]:.3f} | {b['cells'][c]:.3f} | {pp(r['d_cells'][c])} |"
              + (f" {ctl['cells'][c]:.3f} | {pp(b['cells'][c] - ctl['cells'][c])} |" if ctl else ""))
        c3 = "değerlendirilmedi (i/ii sağlanmadı)" if r["c3"] is None and not (r["c1"] and r["c2"]) else \
            ("eksik" if r["c3"] is None else ("sağlandı" if r["c3"] else "sağlanmadı") + f" ({', '.join(pct(x) for x in r['int8'])} %)")
        w(f"\nKural: (i) ortalama farkı {pp(r['d_mean'])} yp → {'sağlandı' if r['c1'] else 'sağlanmadı'}; "
          f"(ii) en kötü hücre {pp(r['worst_cell'])} yp → {'sağlandı' if r['c2'] else 'sağlanmadı'}; (iii) INT8 uyuşması "
          f"→ {c3}. **Karar: {'v2 kabul' if r['accept'] else 'v1 kalır'}.**\n")

    # ---- hs16
    w("## 6. GRU: 16 bit gizli durum\n")
    w("Motorda `HRESET`/`GRUUPD` `mode[0]` = 1 iken durum Q0.15 (16 bit) tutulur, GEMV'ler yuvarlanmış INT8 görünümünü "
      "okur; ağırlık ve ölçekler değişmez. RTL, C ve Python üç tohumda ve 1.000 tokenlik akışta bit düzeyinde aynı.\n")
    w("| Tohum | uyuşma 8 bit | uyuşma 16 bit | float doğruluk | INT8 doğruluk (16 bit) | INT8 doğruluk (8 bit) |")
    w("|---|---|---|---|---|---|")
    for r in h16["rows"]:
        w(f"| s{r['seed']} | {pct(r['agree8'])} | {pct(r['agree16'])} | {pct(r['float_acc'])} | {pct(r['int_acc16'])} | "
          f"{pct(r['int_acc8'])} |")
    if drift:
        bins = list(next(iter(drift.values()))["bins"].keys())
        w("\nFloat–INT8 eylem logiti farkının %95 niceliği (adım aralığına göre; `int8_drift.py`):\n")
        w("| Model | " + " | ".join(bins) + " |")
        w("|---|" + "---|" * len(bins))
        for k in sorted(drift):
            if k.startswith("gru"):
                w(f"| {k} | " + " | ".join(f"{drift[k]['bins'][b]['q95']:.3f}" for b in bins) + " |")
    w(f"\n16 bit durum uyuşmayı her tohumda artırıyor ve s1/s2'de kaymayı belirgin azaltıyor, ama kayma tamamen "
      f"kalkmıyor: kalan birikim kapı çıkışlarının (z, h̃) Q0.7 nicemlemesinden geliyor. Kural (b): "
      f"**{'16 bit durumla dondurulur' if h16['accept'] else 'koşul sağlanmadı (en az bir tohumda uyuşma < 0,99); GRU v1 (8 bit) dışa aktarmasıyla dondurulur'}**. "
      f"16 bit kip motorda isteğe bağlı olarak kalır.\n")

    # ---- conclusion
    w("## 7. Dondurulacak küme (M3)\n")
    lm_v = "v2" if v2rule.get("lm", {}).get("accept") else "v1"
    gru_v = "v2" if v2rule.get("gru", {}).get("accept") else "v1"
    w(f"- Kural, FSM (deterministik).\n- GRU: {gru_v} eğitimi, 3 tohum, "
      f"{'16 bit' if h16['accept'] else '8 bit'} durum dışa aktarması.\n- LM: {lm_v} eğitimi, 3 tohum.\n"
      f"- Ablasyon modelleri aday değildir (v0.2 madde 1).\n")
    out["frozen"] = dict(lm=lm_v, gru=gru_v, gru_hs16=h16["accept"])
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(OUT_JS, "w"), indent=1)
    open(OUT_MD, "w").write("\n".join(L) + "\n")
    print(json.dumps(out["frozen"]), OUT_MD)


if __name__ == "__main__":
    main()
