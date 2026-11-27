"""S1 mechanism analyses on saved checkpoints (runs_ext/ckpt, added after the protocol, 2026-10-21).

  1 EMA: learned per-channel decay a (weight of lag k is (1-a) a^k); half-life ln 0.5 / ln a, in interactions.
  2 Mamba: how much the step size varies with the input. For every channel, the coefficient of variation of
    Delta_t over the real positions of the test users; reported as the median over channels and blocks.
  3 Freezing selectivity at test time: Delta_t, B_t, C_t are replaced by their averages over all real positions of
    the test histories (per channel for Delta, per state dimension for B and C). The trained selective model
    then becomes a time-invariant system; the loss of NDCG@10 measures how much the trained model relies on
    input-dependent parameters. Variants: freeze all three, only Delta, only B and C.
Writes runs_ext/mech.json and appends a section to RESULTS_EXT.md when run with --report.
Usage (WSL): python s1_mech.py [datasets...]
"""
import os, sys, json, glob, re
import numpy as np, torch, torch.nn.functional as F
import s1_lib as S, s1_ext as X

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
RX = os.environ.get("S1_RUNS_EXT", os.path.join(ROOT, "results", "runs_ext"))
OUTP = f"{RX}/mech.json"
_orig = S.SSM.forward


def fwd(self, x, mask):
    mode = getattr(self, "_mode", None)
    if not self.selective or mode is None:
        return _orig(self, x, mask)
    Bn, Ln, _ = x.shape
    xi, z = self.in_proj(x).chunk(2, -1)
    xi = xi * mask
    xi = F.silu(self.conv(xi.transpose(1, 2))[..., :Ln].transpose(1, 2)) * mask
    A = -torch.exp(self.A_log.float())
    dt, Bm, Cm = torch.split(self.x_proj(xi), [self.dt_rank, self.N, self.N], -1)
    dt = F.softplus(self.dt_proj(dt))
    if mode == "collect":
        m = mask                                                        # (B, L, 1)
        self._acc["n"] += m.sum().item()
        self._acc["dt"] += (dt * m).sum((0, 1)).double()
        self._acc["dt2"] += (dt ** 2 * m).sum((0, 1)).double()
        self._acc["B"] += (Bm * m).sum((0, 1)).double()
        self._acc["C"] += (Cm * m).sum((0, 1)).double()
    else:
        if mode in ("freeze_all", "freeze_dt"):
            dt = self._mean["dt"].to(dt).expand(Bn, Ln, -1)
        if mode in ("freeze_all", "freeze_bc"):
            Bm = self._mean["B"].to(Bm).expand(Bn, Ln, -1); Cm = self._mean["C"].to(Cm).expand(Bn, Ln, -1)
    if x.is_cuda and S.selective_scan_fn is not None:
        y = S.selective_scan_fn(xi.transpose(1, 2).contiguous().float(), dt.transpose(1, 2).contiguous().float(), A,
                                Bm.transpose(1, 2).contiguous().float(), Cm.transpose(1, 2).contiguous().float(),
                                self.D.float(), delta_softplus=False).transpose(1, 2)
    else:
        dA = torch.exp(dt.unsqueeze(-1) * A)
        dBx = dt.unsqueeze(-1) * Bm.unsqueeze(2) * xi.unsqueeze(-1)
        h = x.new_zeros(Bn, self.di, self.N); ys = []
        for t in range(Ln):
            h = dA[:, t] * h + dBx[:, t]
            ys.append((h * Cm[:, t].unsqueeze(1)).sum(-1))
        y = torch.stack(ys, 1) + xi * self.D
    return self.out_proj(y * F.silu(z))


S.SSM.forward = fwd


def ndcg10(r):
    return float(np.where(r < 10, 1 / np.log2(r + 2), 0).mean())


def mamba_analysis(data, path):
    r = json.load(open(path))
    model = S.Seq(data["nI"], "mamba", d=r["d"], drop=r["drop"]).to(S.DEV)
    model.load_state_dict(torch.load(path.replace(".json", ".pt").replace(RX + "/", RX + "/ckpt/"), map_location=S.DEV))
    model.eval()
    ssms = [m for m in model.mix]
    for m in ssms:
        m._mode = "collect"
        m._acc = {"n": 0.0, "dt": 0, "dt2": 0, "B": 0, "C": 0}
    clean = X.ranks_ext(model, data, "test", None)[0]
    out = {"clean": ndcg10(clean), "json_clean": r["test"]["NDCG@10"], "cv_dt": []}
    for m in ssms:
        a = m._acc; n = a["n"]
        mu = a["dt"] / n; var = a["dt2"] / n - mu ** 2
        out["cv_dt"].append(float(torch.median(var.clamp(min=0).sqrt() / mu).item()))
        out.setdefault("mean_dt", []).append(float(mu.median().item()))
        m._mean = {"dt": (a["dt"] / n).float(), "B": (a["B"] / n).float(), "C": (a["C"] / n).float()}
    for mode in ("freeze_all", "freeze_dt", "freeze_bc"):
        for m in ssms:
            m._mode = mode
        out[mode] = ndcg10(X.ranks_ext(model, data, "test", None)[0])
    for m in ssms:
        m._mode = None
    return out


if __name__ == "__main__":
    dss = sys.argv[1:] or ["baby", "sports", "clothing", "ml1m"]
    res = json.load(open(OUTP)) if os.path.exists(OUTP) else {}
    for ds in dss:
        data = X.load(ds)
        ph = "ml20m" if ds == "ml20m" else "ckpt"                      # ML-20M keeps checkpoints of seed 0 only
        for p in sorted(glob.glob(f"{RX}/{ph}_{ds}_mamba_*_s*.json")):
            key = os.path.basename(p)[:-5]
            if key in res or not os.path.exists(f"{RX}/ckpt/{key}.pt"):
                continue
            res[key] = mamba_analysis(data, p)
            print(key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[key].items()}, flush=True)
            json.dump(res, open(OUTP, "w"), indent=1)
        for p in sorted(glob.glob(f"{RX}/{ph}_{ds}_ema_*_s*.json")):
            key = os.path.basename(p)[:-5]
            r = json.load(open(p))
            a = np.array(r.get("mech", {}).get("ema_decay", []))
            if a.size:
                hl = np.log(0.5) / np.log(np.clip(a, 1e-6, 1 - 1e-6))
                res[key] = {"median_a": [float(np.median(x)) for x in a], "median_halflife": [float(np.median(x)) for x in hl],
                            "q10_a": [float(np.quantile(x, .1)) for x in a], "q90_a": [float(np.quantile(x, .9)) for x in a],
                            "share_a_below_0.5": [float((x < .5).mean()) for x in a]}
                print(key, res[key], flush=True)
        json.dump(res, open(OUTP, "w"), indent=1)
