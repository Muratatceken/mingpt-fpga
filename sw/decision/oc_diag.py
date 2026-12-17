"""OC/A diagnosis (WP3.6): what the training corpus teaches after a single over-current event.

    python3 oc_diag.py [train|train_v2]     -> docs/decision/sonuclar/oc_diagnosis.json (one block per corpus)

Validation OC pairs: member A has one OC event at t0-1 (transient, label NORMAL), member B a second one (intermittent,
label KISITLI_MOD).  The question is whether the corpus contains the "A-like" context with the right label.
A-like position k: the current reading at step k-1 is an OC event (I bin >= THR), the event was answered with
YUKU_KAPAT at k-1, no earlier event in the episode, step k itself is not an event.  B-like: same with at least one
earlier event.  THR = 9 separates the validation OC events (bins 9-13) from every pre-event reading (bins <= 8).
Labels at such positions depend on the hidden fault kind (intermittent requires KISITLI_MOD from its first event),
so for a history-only policy the A-like context is ambiguous; the label share is what a calibrated model learns.
"""
import json
import os
import sys

import numpy as np

from contract import ACT_BASE, I_BASE, I_INV, PAD, ROOT
from train_policy import load_val

THR = 9
OUT = os.path.join(ROOT, "docs", "decision", "sonuclar", "oc_diagnosis.json")


def ibin(tok):
    return np.where(tok == I_INV, -1, tok - I_BASE)


def corpus_stats(name):
    z = np.load(os.path.join(ROOT, "data", "decision", name, "train.npz"))
    X, Y = z["X"].astype(np.int64), z["Y"].astype(np.int64)
    with open(os.path.join(ROOT, "data", "decision", name, "train_info.json")) as f:
        info = json.load(f)
    S = (X.shape[1] - 1) // 5
    I, ACT, LAB = ibin(X[:, 2::5][:, :S]), X[:, 5::5][:, :S] - ACT_BASE, Y[:, 4::5][:, :S]
    valid = X[:, 5::5][:, :S] != PAD
    ev = (I >= THR) & valid
    before = np.cumsum(ev, 1) - ev
    out = {}
    for nm, cond in (("A_like", before == 0), ("B_like", before >= 1)):
        m = np.zeros_like(ev)
        m[:, 1:] = ev[:, :-1] & (ACT[:, :-1] == 1) & cond[:, :-1] & (LAB[:, 1:] >= 0) & ~ev[:, 1:]
        r, c = np.nonzero(m)
        lab = LAB[r, c]
        kinds = np.array([info[i]["kind"] + ("/" + info[i]["template"] if info[i]["kind"] == "template" else "")
                          for i in r])
        out[nm] = dict(n=int(len(lab)), label_dist=np.bincount(lab, minlength=4).tolist(),
                       p_normal=float((lab == 0).mean()) if len(lab) else None,
                       by_source={k: np.bincount(lab[kinds == k], minlength=4).tolist() for k in np.unique(kinds)})
    out["n_episodes"] = len(X)
    out["oc_template_share"] = float(np.mean([i["kind"] == "template" and i["template"] == "OC" for i in info]))
    return out


def val_oc():
    seq, y, acc, meta = load_val()
    t0 = meta[0]["t0"]
    res = {}
    for mem in ("A", "B"):
        idx = [j for j, m in enumerate(meta) if m["template"] == "OC" and m["member"] == mem]
        I = ibin(seq[idx][:, 2::5][:, :t0 + 1])
        res[mem] = dict(n=len(idx), event_bins_t0m1=sorted(set(I[:, t0 - 1].tolist())),
                        max_bin_before_event=int(I[:, :t0 - 1].max()), label_dist=np.bincount(y[idx], minlength=4).tolist())
    return res


def main(names):
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    res["threshold_I_bin"] = THR
    res["val_OC"] = val_oc()
    for n in names:
        res[n] = corpus_stats(n)
        a = res[n]["A_like"]
        print(f"{n}: A-like n {a['n']} labels {a['label_dist']} P(NORMAL) {a['p_normal']:.3f}; "
              f"B-like {res[n]['B_like']['label_dist']}")
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:] or ["train"])
