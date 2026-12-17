"""Benchmark freeze record (WP2.6, M2): compare a regenerated corpus with the committed manifests.

    python3 benchmark.py <regenerated manifest dir>     -> sw/decision/manifests/benchmark_v1.json
Called by scripts/dec_benchmark.sh after `dataset.py all` and `dataset.py train_v2` into a temporary tree.
Compared per split: content checksums (pair sequences, labels, acceptable sets; training X/Y), scenario counts per
cell.  Also records the closed-loop scenario sets (D5.1) by the sha256 of their parameter arrays: val_cl is the
dry-run set, test_cl is generated here only to pre-register its checksum (no policy is run on it).
"""
import json
import os
import subprocess
import sys

from closed_loop import METRIC_VERSION, N_STEPS, cl_scenarios, params_sha
from contract import ROOT, contract_hash

MAN = os.path.join(ROOT, "sw", "decision", "manifests")
KEYS = {"val": ("n_pairs", "seq_sha256", "y_sha256", "acc_sha256", "counts"),
        "test": ("n_pairs", "seq_sha256", "y_sha256", "acc_sha256", "counts"),
        "train": ("n_episodes", "X_sha256", "Y_sha256", "n_labels", "label_dist"),
        "train_v2": ("n_episodes", "X_sha256", "Y_sha256", "n_labels", "label_dist", "base_X_sha256")}


def main(regen_dir):
    out = dict(benchmark="v1", contract_sha256=contract_hash(), metric_version=METRIC_VERSION,
               git=subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], text=True).strip(),
               reproduce="make dec-benchmark  (scripts/dec_benchmark.sh: dataset.py all + train_v2 into a temporary "
                         "tree, then this comparison)",
               seed_namespaces=dict(val="val", test="test", train="train", train_v2="train_v2_oc",
                                    closed_loop_val="val_cl", closed_loop_test="test_cl"),
               splits={}, all_identical=True)
    for split, keys in KEYS.items():
        a = json.load(open(os.path.join(MAN, f"{split}_manifest.json")))
        b = json.load(open(os.path.join(regen_dir, f"{split}_manifest.json")))
        same = {k: a.get(k) == b.get(k) for k in keys}
        out["splits"][split] = dict(identical=all(same.values()), checked=same,
                                    sha={k: a[k] for k in keys if k.endswith("sha256")})
        out["all_identical"] &= all(same.values())
        print(f"{split:9s} {'identical' if all(same.values()) else 'DIFFERENT: ' + str(same)}")
    out["closed_loop_sets"] = {}
    for name in ("val_cl", "test_cl"):
        P, _, cls = cl_scenarios(name, 1200)
        out["closed_loop_sets"][name] = dict(n=len(cls), steps=N_STEPS, params_sha256=params_sha(P))
    with open(os.path.join(MAN, "benchmark_v1.json"), "w") as f:
        json.dump(out, f, indent=1)
    if not out["all_identical"]:
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1])
