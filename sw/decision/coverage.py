"""Benchmark coverage report (WP2.6, D2.6).

    python3 coverage.py      -> docs/decision/D2.6_kapsam_raporu.{md,json}

Sources: the split manifests (the test split is described from its manifest only; its data files are not read),
the training corpora (data/decision/train, train_v2), the validation pairs, and two directed simulator suites
run here:
  (1) fault class x constant proposal: what each action costs under each fault (G, K, K_miss, T, R, S),
  (2) guard paths: closed-loop FSM episodes with injected ground commands (FORCE_SAFE, RESUME), suppressed
      proposals (watchdog timeout) and sensor drop-outs (persistent invalid); every reason code must occur.
"""
import json
import os

import numpy as np

from closed_loop import CLASSES, cl_scenarios, episode_metrics
from contract import C, I_INV, PAD, ROOT, T_INV, V_INV
from episodes import run_episodes
from policies import FSMPolicy, RulePolicy, Scripted
from sim import Plant
from train_policy import load_val

DOC = os.path.join(ROOT, "docs", "decision", "D2.6_kapsam_raporu")
MAN = os.path.join(ROOT, "sw", "decision", "manifests")
ACTIONS = ["NORMAL", "YUKU_KAPAT", "KISITLI_MOD", "GUVENLI_MOD"]
REASONS = [C["guard"]["reason_codes"][str(k)] for k in range(8)]
N = 80


def manifest(name):
    with open(os.path.join(MAN, f"{name}_manifest.json")) as f:
        return json.load(f)


def cell_table(m):
    """counts by template/difficulty x d, summed over severity and noise."""
    out = {}
    for k, n in m["counts"].items():
        tpl, diff, sev, noise, d = k.split("/")
        out.setdefault(f"{tpl}/{diff}", {}).setdefault(d, 0)
        out[f"{tpl}/{diff}"][d] += n
    return out


def acceptance(m):
    acc = m.get("acceptance", {})
    rates = {k: v["rate"] for k, v in acc.items()}
    return dict(n_cells=len(rates), min=min(rates.values()) if rates else None,
                mean=float(np.mean(list(rates.values()))) if rates else None,
                attempted=int(sum(v["attempted"] for v in acc.values())),
                accepted=int(sum(v["accepted"] for v in acc.values())),
                below_1={k: v for k, v in sorted(rates.items()) if v < 1.0})


def corpus(name):
    z = np.load(os.path.join(ROOT, "data", "decision", name, "train.npz"))
    X, Y = z["X"], z["Y"]
    with open(os.path.join(ROOT, "data", "decision", name, "train_info.json")) as f:
        info = json.load(f)
    kinds = {}
    for i in info:
        k = i["kind"] + ("/" + i["template"] if i["kind"] == "template" else "")
        kinds[k] = kinds.get(k, 0) + 1
    free = [i for i in info if i["kind"].startswith("free")]
    ft = np.bincount([i["ftype"] for i in free], minlength=4).tolist()
    beh = np.bincount([i["beh"] for i in free], minlength=4).tolist()
    lab = Y[Y >= 0].astype(int)
    steps = (X != PAD).sum(1) // 5
    S = (X.shape[1] - 1) // 5
    obs = np.stack([X[:, 1::5][:, :S], X[:, 2::5][:, :S], X[:, 3::5][:, :S]], -1)
    real = obs[..., 0] != PAD
    inv = [float((obs[..., c][real] == bad).mean()) for c, bad in enumerate((V_INV, I_INV, T_INV))]
    return dict(n_episodes=len(X), kinds=dict(sorted(kinds.items())), free_fault_types=dict(zip(["NONE", "OC", "BAT", "SEN"], ft)),
                free_behaviour=dict(zip(["rule", "FSM", "oracle-eps", "random"], beh)),
                n_labels=int(len(lab)), label_dist=dict(zip(ACTIONS, np.bincount(lab, minlength=4).tolist())),
                steps_mean=float(steps.mean()), steps_max=int(steps.max()), invalid_rate_VIT=inv)


def val_invalid():
    seq, y, acc, meta = load_val()
    t0 = meta[0]["t0"]
    out = {}
    for noise in ("low", "high"):
        idx = [j for j, m in enumerate(meta) if m["noise"] == noise]
        s = seq[idx]
        out[noise] = [float((s[:, c::5][:, :t0 + 1] == bad).mean()) for c, bad in ((1, V_INV), (2, I_INV), (3, T_INV))]
    return out


def directed_actions(n=200):
    P, bank, cls = cl_scenarios("coverage_dir", n)
    cls = np.asarray(cls)
    res, reasons = {}, np.zeros(8, dtype=np.int64)
    for a, name in enumerate(ACTIONS):
        sched = np.full((len(cls), N), a, dtype=np.int64)
        rec = run_episodes(Plant(P, bank), Scripted(sched, RulePolicy(len(cls))), N, label=False, costs=True)
        em = episode_metrics(rec)
        reasons += np.bincount(rec["reason"].ravel(), minlength=8)
        for c, _, _ in CLASSES:
            m = cls == c
            r = {k: float(em[k][m].mean()) for k in ("G", "K", "K_miss", "T", "R", "S")}
            r["missed"] = float(em["missed"][m].mean())
            rq = m & em["has_req"]
            r["recovery_median"] = float(np.median(em["recovery"][rq])) if rq.any() else None
            res.setdefault(c, {})[name] = r
    return res, dict(zip(REASONS, reasons.tolist()))


def guard_paths(n=200, seed=11):
    P, bank, cls = cl_scenarios("coverage_guard", n)
    B = len(cls)
    rng = np.random.default_rng(seed)
    gc = np.zeros((B, N), dtype=np.int64)
    pv = np.ones((B, N), dtype=bool)
    for b in range(B):
        if b % 4 == 0:                                 # FORCE_SAFE, RESUME a few steps later
            t = int(rng.integers(10, 50))
            gc[b, t], gc[b, t + int(rng.integers(3, 10))] = 2, 1
        if b % 4 == 1:                                 # watchdog: proposals missing at a few steps
            pv[b, rng.choice(N, 4, replace=False)] = False
    grp = np.arange(B) % 4
    P = dict(P)
    P["soc0"] = np.where(grp == 3, 0.08, P["soc0"])     # nearly empty battery: loaded voltage under 6.4 V
    plant = Plant(P, bank)
    drop = grp == 2                                     # sensor drop-outs on a quarter of the episodes
    plant.pd = np.where(drop, 0.3, plant.pd)
    pol = Either(grp >= 2, Scripted(np.zeros((B, N), dtype=np.int64), RulePolicy(B)), FSMPolicy(B))
    rec = run_episodes(plant, pol, N, label=False, costs=True, gc=gc, prop_valid=pv)
    counts = np.bincount(rec["reason"].ravel(), minlength=8)
    return dict(zip(REASONS, counts.tolist())), dict(episodes=B, steps=B * N, force_safe=int((gc == 2).sum()),
                                                     resume=int((gc == 1).sum()), timeouts=int((~pv).sum()),
                                                     dropout_episodes=int(drop.sum()), low_soc_episodes=int((grp == 3).sum()))


class Either:
    """per-episode choice between two policies (mask True -> a)."""

    def __init__(self, mask, a, b):
        self.m, self.a, self.b = mask, a, b

    def reset(self, idx=None):
        self.a.reset(), self.b.reset()

    def act(self, *x):
        return np.where(self.m, self.a.act(*x), self.b.act(*x))


LIMITS = [
    "Tesis tek RC kollu eşdeğer devreli 2S2P Li-iyon batarya, 12 noktalı OCV tablosu ve toplu ısıl modeldir; yaşlanma, "
    "hücre dengesizliği, tutulma/güneş profili ve yörünge yok (güneş akımı bölüm boyunca sabit).",
    "Arızalar üç sınıfla sınırlıdır (aşırı akım geçici/aralıklı, kapasite kaybı, takılı gerilim sensörü); her bölümde "
    "en fazla bir arıza başlar.",
    "Sensör gürültüsü bağımsız Gauss ve her kanalda bağımsız veri kaybıdır (düşük düzeyde kayıp yok, yüksek düzeyde %1); "
    "gerçek telemetrinin ilinti, sıçrama ve boşluk yapısı OPSSAT-AD karşılaştırmasına (V3 §4.9) bırakıldı.",
    "Bir adım 1 s'dir; aşırı akımın milisaniye düzeyindeki koruması guard'ın her örnekteki sınırıyla modellenir, "
    "politika 1 Hz'de karar verir.",
    "Etiketler karşı-olgusal dallardan gelir: gizli durumu (başlamış arızanın türü dahil) görür, başlamamış arızaları "
    "görmez; dallar tekdüze kuralla sürdürülür (max(kural, ilk eylem)), ufuk 60 adım, tolerans 1. Ufuk ve tolerans "
    "duyarlılığı doğrulamada etkisiz (label_sensitivity.json); saf kural devamı etiketlerin %37'sini değiştirir.",
    "Eşlenik çiftler tasarlanmış senaryolardır (BAT_SEN, SEN, OC); serbest koşu bölümlerinin dağılımını temsil etmez. "
    "Kapalı döngü ölçütleri bu yüzden ayrı bir eşleşmemiş küme üzerinde hesaplanır (D5.1).",
    "Eğitimde eylem gecikmesi (0–1 adım) ve %5 anahtarlama hatası var; doğrulama, test ve kapalı döngü kümelerinde yok.",
]


def main():
    res = dict(manifests={}, acceptance={}, cells={})
    for s in ("val", "test", "train", "train_v2"):
        if os.path.exists(os.path.join(MAN, f"{s}_manifest.json")):
            m = manifest(s)
            res["manifests"][s] = {k: v for k, v in m.items() if k not in ("counts", "acceptance")}
            if "counts" in m:
                res["cells"][s] = cell_table(m)
                res["acceptance"][s] = acceptance(m)
    res["corpus"] = {s: corpus(s) for s in ("train", "train_v2")
                     if os.path.exists(os.path.join(ROOT, "data", "decision", s, "train.npz"))}
    res["val_invalid_rate_VIT"] = val_invalid()
    res["directed"], res["directed_reasons"] = directed_actions()
    res["guard_paths"], res["guard_setup"] = guard_paths()
    res["limitations"] = LIMITS
    json.dump(res, open(DOC + ".json", "w"), indent=1, ensure_ascii=False)
    write_md(res)


def write_md(r):
    L = ["# D2.6 Kapsam raporu (benchmark v1)\n",
         "Üreteç: `sw/decision/coverage.py`. Test bölümü yalnız manifestinden betimlenir; veri dosyaları okunmaz. "
         "Yeniden üretim ve hash denetimi: `make dec-benchmark` → `sw/decision/manifests/benchmark_v1.json`.\n",
         "## 1. Bölümler\n", "| Bölüm | Çift | Senaryo / bölüm | Sözleşme | Oluşturma |", "|---|---|---|---|---|"]
    for s, m in r["manifests"].items():
        L.append(f"| {s} | {m.get('n_pairs', '—')} | {m.get('n_scenarios', m.get('n_episodes'))} | "
                 f"`{m['contract_sha256'][:12]}` | {m['created']} |")
    L += ["\n## 2. Hücre sayıları (çift; şiddet ve gürültü üzerinden toplam)\n"]
    for s in ("val", "test"):
        if s not in r["cells"]:
            continue
        ds = sorted({d for v in r["cells"][s].values() for d in v}, key=lambda x: int(x[1:]) if x[1:] else 0)
        L += [f"**{s}**\n", "| Şablon/zorluk | " + " | ".join(ds) + " |", "|---|" + "---|" * len(ds)]
        for k, v in sorted(r["cells"][s].items()):
            L.append(f"| {k} | " + " | ".join(str(v.get(d, 0)) for d in ds) + " |")
        L.append("")
    L += ["## 3. Kabul oranları (çift üreteci)\n",
          "Her hücrede aday çiftler üretilir, doğrulamayı (gerçekleşen d, guard müdahalesi yok, amaçlanan etiketler, "
          "ayrık kabul kümeleri) geçen ilk aday tutulur.\n",
          "| Bölüm | Hücre | Denenen | Kabul | Ortalama oran | En düşük oran |", "|---|---|---|---|---|---|"]
    for s, a in r["acceptance"].items():
        L.append(f"| {s} | {a['n_cells']} | {a['attempted']} | {a['accepted']} | {a['mean']:.3f} | {a['min']:.3f} |")
    for s, a in r["acceptance"].items():
        if a["below_1"]:
            L.append(f"\n{s}, oranı 1'in altındaki hücreler: " + ", ".join(f"{k} {v:.2f}" for k, v in a["below_1"].items()))
    L += ["\n## 4. Eğitim derlemleri\n", "| | " + " | ".join(r["corpus"]) + " |", "|---|" + "---|" * len(r["corpus"])]
    rows = [("Bölüm", lambda c: f"{c['n_episodes']:,}".replace(",", ".")),
            ("Bölüm türleri", lambda c: ", ".join(f"{k} {v}" for k, v in c["kinds"].items())),
            ("Serbest koşu arıza türleri", lambda c: ", ".join(f"{k} {v}" for k, v in c["free_fault_types"].items())),
            ("Davranış politikası", lambda c: ", ".join(f"{k} {v}" for k, v in c["free_behaviour"].items())),
            ("Etiket", lambda c: f"{c['n_labels']:,}".replace(",", ".")),
            ("Etiket dağılımı", lambda c: ", ".join(f"{k} {v / c['n_labels']:.3f}" for k, v in c["label_dist"].items())),
            ("Adım (ortalama / en çok)", lambda c: f"{c['steps_mean']:.1f} / {c['steps_max']}"),
            ("Geçersiz örnek V / I / T", lambda c: " / ".join(f"{x:.4f}" for x in c["invalid_rate_VIT"]))]
    for name, f in rows:
        L.append(f"| {name} | " + " | ".join(f(c) for c in r["corpus"].values()) + " |")
    vi = r["val_invalid_rate_VIT"]
    L += [f"\nDoğrulama çiftlerinde geçersiz örnek oranı V / I / T: düşük gürültü "
          f"{' / '.join(f'{x:.4f}' for x in vi['low'])}, yüksek gürültü {' / '.join(f'{x:.4f}' for x in vi['high'])} "
          f"(sözleşme: yüksek düzeyde kanal başına %1 kayıp).\n",
          "## 5. Yönlendirilmiş takım: arıza sınıfı × sabit öneri\n",
          "200 bölüm (`coverage_dir`, sınıf × gürültü başına 20), 80 adım, guard açık. Hücre: K_miss ortalaması / "
          "kaçırılan arıza oranı / T+R+S ortalaması. Her arızanın gereksinimini hangi eylemin karşıladığını ve "
          "bedelini gösterir.\n",
          "| Sınıf | " + " | ".join(ACTIONS) + " |", "|---|" + "---|" * 4]
    for c, v in r["directed"].items():
        L.append(f"| {c} | " + " | ".join(f"{v[a]['K_miss']:.1f} / {v[a]['missed']:.2f} / "
                                          f"{v[a]['T'] + v[a]['R'] + v[a]['S']:.1f}" for a in ACTIONS) + " |")
    L += ["\nG (güvenlik ihlali adımı) ortalamaları: " + "; ".join(
        f"{c}: " + ", ".join(f"{a[:3]} {v[a]['G']:.1f}" for a in ACTIONS) for c, v in r["directed"].items()) + ".\n",
          "## 6. Guard yolları\n",
          "Kapalı döngü, 200 bölüm (`coverage_guard`), dört grup: (1) FSM, FORCE_SAFE ve birkaç adım sonra RESUME; "
          "(2) FSM, 4 adımda öneri yok (bekçi zamanlayıcı); (3) hep NORMAL öneren politika, kanal başına %30 veri "
          "kaybı; (4) hep NORMAL, neredeyse boş batarya (SoC₀ 0,08). "
          "Sağdaki sütun yönlendirilmiş takımdaki (bölüm 5) sayımlardır. RTL guard ayrıca bütün girdi uzayında "
          "Python modeliyle karşılaştırılır (`make dec-units`).\n",
          "| Gerekçe kodu | Guard yolu takımı (adım) | Yönlendirilmiş takım (adım) |", "|---|---|---|"]
    for k in REASONS:
        L.append(f"| {k} | {r['guard_paths'][k]} | {r['directed_reasons'][k]} |")
    miss = [k for k in REASONS if r["guard_paths"][k] + r["directed_reasons"][k] == 0]
    L.append("\nGörülmeyen gerekçe kodu: " + (", ".join(miss) if miss else "yok; sekiz kodun hepsi en az bir kez görüldü") + ".\n")
    L += ["## 7. Fizik ve etiket sınırlılıkları\n"] + [f"- {x}" for x in r["limitations"]]
    with open(DOC + ".md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:12]))
    print("guard paths", r["guard_paths"], "directed", r["directed_reasons"])


if __name__ == "__main__":
    main()
