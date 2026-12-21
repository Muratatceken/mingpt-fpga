"""V3 §4.9: compare the simulator's observation model with OPSSAT-AD (noise, data gaps, anomaly durations).

    <anaconda python> sw/decision/opssat_compare.py            (make dec-opssat)

OPSSAT-AD (Ruszczak et al., CC-BY-4.0, zenodo record 15108715) is downloaded by scripts/get_opssat_ad.sh into
data/opssat_ad/ (not committed).  The same estimators are applied to both data sets:

  noise      sigma = 1.4826 * MAD(diff x) / sqrt(2) over consecutive samples only; divided by the channel's
             operating span (P1..P99 of all nominal values of that channel)  ->  noise-to-range ratio (NRR);
             nominal data only on both sides (OPSSAT-AD: segments without anomaly; ours: fault-free episodes)
  gaps       missing fraction of a segment/episode = samples absent inside gaps / expected samples on the nominal
             grid (OPSSAT-AD has a few neighbours closer than one sampling period, so 1 - n/expected can go negative),
             and the length of every gap in samples
  anomalies  OPSSAT-AD: duration of every anomalous segment; ours: how long the fault signature is present in an
             episode (OC latch intervals, BAT/SEN from onset to episode end, censored at N)

Our telemetry comes from fresh free-running episodes in a separate seed namespace ("opssat_cmp"), driven by the
threshold rule; no benchmark split (and never the test split) is read.  Decision rule of V3 §4.9: the corpus changes
only if our levels lie outside the range of the data.
Outputs: docs/decision/sonuclar/opssat_ad.{json,md}
"""
import csv
import hashlib
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from contract import C  # noqa: E402
from episodes import run_episodes  # noqa: E402
from policies import RulePolicy  # noqa: E402
from sim import F_BAT, F_NONE, F_OC, F_SEN, NoiseBank, Plant, sample_params, seed_of  # noqa: E402

DATA = os.path.join(ROOT, "data", "opssat_ad")
OUT = os.path.join(ROOT, "docs", "decision", "sonuclar")
SHA = {"segments.csv": "d5201e9e751eb2a53a0ff7c11567dc4239f594ea4b479b2aa66fe67ddcbcb9ba",
       "dataset.csv": "b524177da6f516d5c9f63c7acbc385341f0ad42046ef20c1bed2d25e51b98f02"}
# channel meaning from the OPSSAT-AD paper (Ruszczak et al. 2024): CADC0872-0874 magnetometer, the rest photodiodes
KIND = {"CADC0872": "magnetometer", "CADC0873": "magnetometer", "CADC0874": "magnetometer"}
N_EP, N_STEP, MIN_DIFFS = 800, 80, 20


def sigma_mad(x, ok):
    """robust white-noise estimate from first differences over consecutive samples (ok marks valid diffs)."""
    d = np.diff(x)[ok]
    if len(d) < MIN_DIFFS:
        return None
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2.0))


def q(a, ps=(0, 5, 25, 50, 75, 95, 100)):
    a = np.asarray(a, float)
    return {f"p{p}": float(np.percentile(a, p)) for p in ps} | {"mean": float(a.mean()), "n": int(len(a))}


def runs(mask):
    """lengths of the runs of True in a 1-D bool array."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return (np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).tolist()


# ------------------------------------------------------------------ OPSSAT-AD
def opssat():
    for f, h in SHA.items():
        got = hashlib.sha256(open(os.path.join(DATA, f), "rb").read()).hexdigest()
        assert got == h, f"{f}: sha256 {got} (expected {h}); run scripts/get_opssat_ad.sh"
    seg = defaultdict(lambda: {"t": [], "x": []})
    for r in csv.DictReader(open(os.path.join(DATA, "segments.csv"))):
        s = seg[int(r["segment"])]
        s["ch"], s["sp"], s["an"] = r["channel"], int(r["sampling"]), int(r["anomaly"])
        s["t"].append(datetime.strptime(r["timestamp"], "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc).timestamp())
        s["x"].append(float(r["value"]))
    for s in seg.values():
        s["t"], s["x"] = np.array(s["t"]), np.array(s["x"])
        s["k"] = np.rint(np.diff(s["t"]) / s["sp"]).astype(int)     # sample steps between neighbours
    chans = sorted({s["ch"] for s in seg.values()})
    span = {}
    for c in chans:
        xs = np.concatenate([s["x"] for s in seg.values() if s["ch"] == c and s["an"] == 0])
        span[c] = float(np.percentile(xs, 99) - np.percentile(xs, 1))
    nrr = defaultdict(list)
    zero = defaultdict(int)
    for s in seg.values():
        if s["an"]:
            continue
        sg = sigma_mad(s["x"], s["k"] == 1)
        if sg is None:
            continue
        if sg == 0.0:
            zero[s["ch"]] += 1
        nrr[s["ch"]].append(sg / span[s["ch"]])
    miss, gaps, n_miss, n_exp = [], [], 0, 0
    for s in seg.values():
        exp = int(round((s["t"][-1] - s["t"][0]) / s["sp"])) + 1
        g_ = [int(k - 1) for k in s["k"] if k > 1]
        miss.append(sum(g_) / exp)
        gaps += g_
        n_miss, n_exp = n_miss + sum(g_), n_exp + exp
    an = [s for s in seg.values() if s["an"]]
    dur_s = [float(s["t"][-1] - s["t"][0] + s["sp"]) for s in an]
    dur_n = [len(s["t"]) for s in an]
    nom_s = [float(s["t"][-1] - s["t"][0] + s["sp"]) for s in seg.values() if not s["an"]]
    pooled = np.concatenate([np.array(v) for v in nrr.values()])
    return {
        "source": "OPSSAT-AD, Ruszczak et al., zenodo 15108715 (CC-BY-4.0)",
        "segments": len(seg), "anomalous": len(an), "channels": chans,
        "sampling_s": sorted({s["sp"] for s in seg.values()}),
        "noise": {"per_channel": {c: q(nrr[c]) | {"span": span[c], "kind": KIND.get(c, "photodiode"),
                                                  "zero_mad": zero[c]} for c in chans},
                  "pooled": q(pooled)},
        "gaps": {"missing_fraction": q(miss), "segments_with_gap": int(sum(m > 0 for m in miss)),
                 "missing_fraction_pooled": n_miss / n_exp,
                 "gap_len_samples": q(gaps) if gaps else None, "n_gaps": len(gaps),
                 "single_sample_gaps": int(sum(g == 1 for g in gaps))},
        "anomaly": {"duration_s": q(dur_s), "duration_samples": q(dur_n),
                    "share_longer_than": {str(T): float(np.mean(np.array(dur_s) > T)) for T in (N_STEP, 160)}},
        "nominal_segment_s": q(nom_s),
    }


# ------------------------------------------------------------------ our simulator
def ours():
    res = {"episodes_per_level": N_EP, "steps": N_STEP, "namespace": "opssat_cmp", "levels": {}}
    vals = {"V": [], "I": [], "T": []}                         # nominal (fault-free) values -> operating span
    per = {}
    for lvl, name in ((0, "low"), (1, "high")):
        rng = np.random.default_rng(seed_of("opssat_cmp", name, "params"))
        P = sample_params(rng, N_EP, noise=lvl, train=False)
        bank = NoiseBank([seed_of("opssat_cmp", name, b) for b in range(N_EP)], N_STEP + 2)
        rec = run_episodes(Plant(P, bank), RulePolicy(N_EP), N_STEP, label=False, costs=True)
        per[name] = (P, rec)
        nom = P["ftype"] == F_NONE
        for ch, k, kv in (("V", "v", "vv"), ("I", "i", "iv"), ("T", "t", "tv")):
            vals[ch].append(rec[k][nom][rec[kv][nom]])
    span = {ch: float(np.percentile(np.concatenate(v), 99) - np.percentile(np.concatenate(v), 1))
            for ch, v in vals.items()}
    for name, (P, rec) in per.items():
        out = {"sigma_set": {ch: C["noise"][name][k] for ch, k in (("V", "V_mV"), ("I", "I_mA"), ("T", "T_dC"))},
               "dropout_set": C["noise"][name]["dropout"], "noise": {}, "gaps": {}}
        for ch, k, kv in (("V", "v", "vv"), ("I", "i", "iv"), ("T", "t", "tv")):
            nr, miss, gl = [], [], []
            for b in range(N_EP):
                x, ok = rec[k][b].astype(float), rec[kv][b]
                if P["ftype"][b] == F_NONE:                            # noise: nominal episodes only
                    sg = sigma_mad(x[ok], np.diff(np.flatnonzero(ok)) == 1)
                    if sg is not None:
                        nr.append(sg / span[ch])
                miss.append(1.0 - ok.mean())
                gl += runs(~ok)
            out["noise"][ch] = q(nr) | {"span": span[ch]}
            out["gaps"][ch] = {"missing_fraction": q(miss), "gap_len_samples": q(gl) if gl else None,
                               "n_gaps": len(gl)}
        # how long the fault signature is present (censored at the episode end)
        ft, on = P["ftype"], P["f_onset"]
        dur = {"OC": [], "BAT": [], "SEN": []}
        for b in range(N_EP):
            if ft[b] == F_OC:
                dur["OC"] += runs(rec["oc_in"][b].astype(bool))
            elif ft[b] in (F_BAT, F_SEN) and on[b] < N_STEP:
                dur["BAT" if ft[b] == F_BAT else "SEN"].append(int(N_STEP - on[b]))
        out["fault_duration_s"] = {k: (q(v) if v else None) for k, v in dur.items()}
        out["fault_free_episodes"] = int((ft == F_NONE).sum())
        res["levels"][name] = out
    res["span"] = span
    return res


def verdict(o, s):
    """V3 §4.9: inside / outside the range of the data, with the percentile rank inside the pooled distribution."""
    pooled = []
    for c, v in o["noise"]["per_channel"].items():
        pooled.append(v)
    lo, hi = o["noise"]["pooled"]["p0"], o["noise"]["pooled"]["p100"]
    p5, p95 = o["noise"]["pooled"]["p5"], o["noise"]["pooled"]["p95"]
    ch_med = [v["p50"] for v in o["noise"]["per_channel"].values()]
    rows = {}
    for lvl, L in s["levels"].items():
        for ch, v in L["noise"].items():
            m = v["p50"]
            rows[f"{ch}/{lvl}"] = {"nrr": m, "inside_range": bool(lo <= m <= hi), "inside_p5_p95": bool(p5 <= m <= p95),
                                   "inside_channel_medians": bool(min(ch_med) <= m <= max(ch_med))}
    mf = o["gaps"]["missing_fraction"]
    gaps = {lvl: {"dropout": L["dropout_set"], "inside_range": bool(mf["p0"] <= L["dropout_set"] <= mf["p100"])}
            for lvl, L in s["levels"].items()}
    ad = o["anomaly"]["duration_s"]
    ours_d = [x for L in s["levels"].values() for v in L["fault_duration_s"].values() if v for x in (v["p0"], v["p100"])]
    anom = {"ours_min_s": min(ours_d), "ours_max_s": max(ours_d), "opssat_min_s": ad["p0"], "opssat_max_s": ad["p100"],
            "opssat_share_longer_than_episode": o["anomaly"]["share_longer_than"][str(N_STEP)],
            "episode_s": N_STEP}
    change = not (all(r["inside_range"] for r in rows.values()) and all(g["inside_range"] for g in gaps.values()))
    # anomaly durations are not a level of the observation model: BAT/SEN persist to the episode end (censored), OC
    # latch intervals end when a correct action sheds the load; they are reported, not part of the change rule
    return {"noise": rows, "gaps": gaps, "anomaly": anom, "corpus_change_required": change}


def fmt(x, nd=4):
    return f"{x:.{nd}f}".replace(".", ",")


def report(o, s, v):
    L = []
    L.append("# OPSSAT-AD ile gözlem modeli karşılaştırması (V3 §4.9)\n")
    L.append("Üretici: `sw/decision/opssat_compare.py`. Veri: OPSSAT-AD (Ruszczak vd., zenodo 15108715, CC-BY-4.0), "
             f"{o['segments']} parça, {len(o['channels'])} kanal (3 manyetometre, 6 fotodiyot), örnekleme "
             f"{', '.join(str(x) for x in o['sampling_s'])} s; {o['anomalous']} parça anomali. Bizim veri: ayrı bir tohum "
             f"ad alanında (`opssat_cmp`) düzey başına {s['episodes_per_level']} serbest bölüm × {s['steps']} adım, "
             "kural politikasıyla. Benchmark bölümleri (test dahil) okunmadı.\n")
    L.append("İki veri kümesine aynı tahminciler uygulandı. Gürültü: ardışık örneklerin farkının MAD'ı "
             "(σ = 1,4826·MAD/√2), kanalın çalışma aralığına (nominal değerlerin P1–P99 genişliği) bölünür; buna "
             "gürültü/aralık oranı (NRR) diyoruz. Veri boşluğu: beklenen örnek sayısına göre eksik oran ve her "
             "boşluğun örnek cinsinden uzunluğu. Anomali süresi: OPSSAT-AD'de anomali parçasının süresi; bizde arıza "
             "izinin bölümde görünür kaldığı süre (BAT/SEN bölüm sonunda kesilir).\n")
    L.append("## Gürültü/aralık oranı (NRR, medyan; parantezde P5–P95; iki tarafta da yalnız nominal veri)\n")
    L.append("| Kanal | Tür | parça | NRR medyan | P5–P95 |\n|---|---|---|---|---|")
    for c, x in o["noise"]["per_channel"].items():
        L.append(f"| {c} | {x['kind']} | {x['n']} | {fmt(x['p50'])} | {fmt(x['p5'])}–{fmt(x['p95'])} |")
    pz = o["noise"]["pooled"]
    L.append(f"| **OPSSAT-AD hepsi** | | {pz['n']} | {fmt(pz['p50'])} | {fmt(pz['p5'])}–{fmt(pz['p95'])} "
             f"(min {fmt(pz['p0'])}, maks {fmt(pz['p100'])}) |")
    for lvl, Lv in s["levels"].items():
        for ch, x in Lv["noise"].items():
            L.append(f"| bizim {ch}, {lvl} (σ = {Lv['sigma_set'][ch]}) | simülatör | {x['n']} | {fmt(x['p50'])} | "
                     f"{fmt(x['p5'])}–{fmt(x['p95'])} |")
    L.append("")
    L.append("## Veri boşlukları\n")
    g = o["gaps"]
    gl = g["gap_len_samples"]
    L.append(f"OPSSAT-AD: toplam eksik oran %{fmt(100 * g['missing_fraction_pooled'], 2)}; "
             f"{g['segments_with_gap']}/{o['segments']} parçada en az bir boşluk; {g['n_gaps']} boşluk, uzunluk "
             f"medyanı {gl['p50']:.0f}, P95 {gl['p95']:.0f}, en uzun {gl['p100']:.0f} örnek; tek örneklik boşluk "
             f"{g['single_sample_gaps']}.\n")
    for lvl, Lv in s["levels"].items():
        x = Lv["gaps"]["V"]
        L.append(f"Bizim {lvl}: ayarlanan kayıp olasılığı %{fmt(100 * Lv['dropout_set'], 1)} (kanal başına bağımsız); "
                 f"ölçülen ortalama %{fmt(100 * x['missing_fraction']['mean'], 2)}, "
                 + (f"{x['n_gaps']} boşluk, en uzun {x['gap_len_samples']['p100']:.0f} örnek." if x["gap_len_samples"]
                    else "boşluk yok."))
    L.append("")
    L.append("## Anomali süreleri (s)\n")
    a = o["anomaly"]["duration_s"]
    L.append(f"OPSSAT-AD anomali parçaları: medyan {a['p50']:.0f} s, P5–P95 {a['p5']:.0f}–{a['p95']:.0f} s, "
             f"min {a['p0']:.0f}, maks {a['p100']:.0f} s.\n")
    for lvl, Lv in s["levels"].items():
        parts = []
        for k, x in Lv["fault_duration_s"].items():
            if x:
                parts.append(f"{k} medyan {x['p50']:.0f} s ({x['p0']:.0f}–{x['p100']:.0f})")
        L.append(f"Bizim {lvl}: " + "; ".join(parts) + ".")
    L.append("")
    L.append("## Karar (V3 §4.9: derlem yalnız düzeylerimiz verinin aralığı dışındaysa değişir)\n")
    for k, r in v["noise"].items():
        L.append(f"- Gürültü {k}: NRR {fmt(r['nrr'])}; OPSSAT-AD aralığında: {'evet' if r['inside_range'] else 'HAYIR'}"
                 f"; P5–P95 içinde: {'evet' if r['inside_p5_p95'] else 'hayır'}; kanal medyanları arasında: "
                 f"{'evet' if r['inside_channel_medians'] else 'hayır'}.")
    for k, r in v["gaps"].items():
        L.append(f"- Veri kaybı {k} (%{fmt(100 * r['dropout'], 1)}): OPSSAT-AD parça aralığında: "
                 f"{'evet' if r['inside_range'] else 'HAYIR'}.")
    an = v["anomaly"]
    L.append(f"- Anomali süreleri bir gözlem düzeyi değil, kurala girmez. OPSSAT-AD anomali parçalarında bizim "
             f"bütün bölümümüzden ({an['episode_s']} s) uzun sürenlerin payı "
             f"%{fmt(100 * an['opssat_share_longer_than_episode'], 0)}. Bizde BAT ve SEN arızaları bölüm sonuna kadar sürüyor (süre bölüm sonunda kesiliyor), "
             "yani karar penceresi boyunca kalıcı arıza varsayımı veriyle uyumlu. OC kilitlenme aralıkları kısa, "
             "çünkü doğru eylem (yükü kapatmak) onu bitiriyor; bu politikanın sonucu, sensör akışının özelliği "
             "değil. OPSSAT-AD'de parça, anomali içeren pencerenin tamamıdır; süre anomalinin kendisi için üst sınırdır.")
    L.append(f"\n**Derlem değişikliği gerekli mi:** {'EVET' if v['corpus_change_required'] else 'hayır'}.\n")
    L.append("## Sınırlılıklar\n")
    L.append("- OPSSAT-AD'nin kanalları güç alt sistemi değil (manyetometre ve fotodiyot). Karşılaştırma gerilim/akım "
             "fiziğini değil, telemetrinin genel özelliklerini (gürültü düzeyi, boşluk ve anomali süresi) sınar.\n"
             "- Fark tabanlı tahminci yavaş değişimi de gürültü sayar; 5 s örneklemeli kanallarda NRR üst sınırdır.\n"
             "- OPSSAT-AD'deki boşluklar seyrek ama uzun (çok örneklik); bizim kayıp modeli tek örneklik ve bağımsız. "
             "Bu yapı farkı düzeylerin aralık içinde olmasından bağımsız bir sınırlılık olarak raporlanır.")
    return "\n".join(L) + "\n"


def main():
    o, s = opssat(), ours()
    v = verdict(o, s)
    os.makedirs(OUT, exist_ok=True)
    json.dump({"opssat": o, "ours": s, "verdict": v}, open(os.path.join(OUT, "opssat_ad.json"), "w"), indent=1)
    open(os.path.join(OUT, "opssat_ad.md"), "w").write(report(o, s, v))
    print(json.dumps(v, indent=1))


if __name__ == "__main__":
    main()
