"""Inference latency of every mixer on an idle GPU (added after the protocol): full-catalogue scoring of 2,048 test
users in batches of 512, after one warm-up pass; median of 5 repetitions of s1_lib.latency (each 5 passes).
The recency filter is timed both as the loop used in the main runs and with the selective-scan kernel.
Weights do not affect the timing, so freshly initialised models are used. Writes runs_ext/latency.json.
Usage (WSL, GPU idle): python latency_ext.py
"""
import os, json
import numpy as np, torch
import s1_lib as S, s1_ext as X

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
RX = os.environ.get("S1_RUNS_EXT", os.path.join(ROOT, "results", "runs_ext"))
out = {}
for ds in ("sports", "ml1m"):
    data = X.load(ds)
    for kind in ("last", "mean", "ema", "ema_w1", "lti", "mamba", "sasrec", "gru", "m4r"):
        torch.manual_seed(0)
        m = X.build(kind, data["nI"]).to(S.DEV).eval()
        t = [S.latency(m, data) for _ in range(5)]
        out[f"{ds}|{kind}"] = dict(ms_per_user=float(np.median(t)), all=[float(x) for x in t],
                                   params=sum(p.numel() for p in m.parameters()))
        print(ds, kind, round(np.median(t), 4), out[f"{ds}|{kind}"]["params"], flush=True)
        del m; torch.cuda.empty_cache()
json.dump(out, open(f"{RX}/latency.json", "w"), indent=1)
