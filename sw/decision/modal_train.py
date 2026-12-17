"""Run train_policy.py jobs on Modal (cloud GPU) instead of this machine.

    modal run sw/decision/modal_train.py --model lmw32 --tag abl --seeds 0,1,2
    MODAL_GPU=L4 modal run sw/decision/modal_train.py --model gru --data train_v2 --tag v2 --seeds 0,1,2
Each (lr, seed) job runs train_policy.run_one in its own container (same recipe, seeds and validation; device cuda)
and its <model>_lr<lr>_s<seed>.{pt,json} come back to model/decision/runs/<tag>/ (the json also records the
Modal GPU). Uploaded: the training code (contract, models, train_policy, sw/zoo/models.py), the contract spec, the
train / train_v2 manifests and data/decision/{train, train_v2, val}. The test split (data and manifest) is never
uploaded.
"""
import json
import os

import modal

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
R = "/root/bitirme"
DEC = "sw/decision"
GPU = os.environ.get("MODAL_GPU", "T4")

image = modal.Image.debian_slim(python_version="3.11").pip_install("torch==2.5.1", "numpy==1.26.4")
for f in ("contract.py", "models_dec.py", "train_policy.py", "spec/contract_v0.json",
          "manifests/train_manifest.json", "manifests/train_v2_manifest.json"):
    image = image.add_local_file(os.path.join(ROOT, DEC, f), f"{R}/{DEC}/{f}")
image = image.add_local_file(os.path.join(ROOT, "sw", "zoo", "models.py"), f"{R}/sw/zoo/models.py")
for d in ("train", "train_v2", "val"):
    image = image.add_local_dir(os.path.join(ROOT, "data", "decision", d), f"{R}/data/decision/{d}")

app = modal.App("bitirme-dec-train", image=image)


@app.function(gpu=GPU, cpu=2.0, timeout=4 * 3600)
def train(job):
    import sys
    sys.path.insert(0, f"{R}/{DEC}")
    os.chdir(f"{R}/{DEC}")
    assert not os.path.exists(f"{R}/data/decision/test")
    import train_policy as tp
    stem, acc, pacc = tp.run_one(job)
    out = {}
    for ext in (".pt", ".json"):
        with open(stem + ext, "rb") as fh:
            out[os.path.basename(stem) + ext] = fh.read()
    return dict(files=out, acc=acc, pair_acc=pacc)


@app.local_entrypoint()
def main(model: str = "lm", tag: str = "v1", lrs: str = "1e-3", seeds: str = "0", steps: int = 6000,
         batch: int = 64, eval_every: int = 1000, data: str = "train"):
    jobs = [dict(model=model, tag=tag, lr=float(lr), seed=int(s), steps=steps, batch=batch, eval_every=eval_every,
                 device="cuda", threads=2, data=data) for lr in lrs.split(",") for s in seeds.split(",")]
    out_dir = os.path.join(ROOT, "model", "decision", "runs", tag)
    os.makedirs(out_dir, exist_ok=True)
    for res in train.map(jobs, order_outputs=False):
        for name, blob in res["files"].items():
            if name.endswith(".json"):
                rec = json.loads(blob)
                rec["compute"] = dict(host="modal", gpu=GPU)
                blob = json.dumps(rec, indent=1).encode()
            with open(os.path.join(out_dir, name), "wb") as fh:
                fh.write(blob)
        print(f"DONE {model} {tag}: val acc {res['acc']:.3f} pair acc {res['pair_acc']:.3f}", flush=True)
