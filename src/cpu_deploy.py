"""CPU deployment check (plan S2, E8; added after the protocol).

The time-invariant mixers have fixed recurrence coefficients, so their impulse response can be computed once and
applied as a causal depth-wise convolution: for the LTI SSM, k_c[l] = sum_n C_n * dt_c * B_n * exp(l * dt_c * A_{c,n})
(plus D_c at l = 0); for the recency filter, k_c[l] = (1 - a_c) a_c^l. The selective mixer has no such form and needs
its scan, which on a CPU without the CUDA kernel is a loop over positions.
1. checks that the convolution form gives the same mixer outputs as the recurrence (random weights);
2. times full-catalogue scoring per user on the CPU (encoder + scores for all items), batch 1 and batch 256.
Writes runs_ext/cpu_deploy.json.  Usage (WSL): DEV=cpu NT=4 python cpu_deploy.py
"""
import os, json, time
import numpy as np, torch, torch.nn.functional as F
import s1_lib as S, s1_ext as X

assert S.DEV.type == "cpu", "run with DEV=cpu"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
RX = os.environ.get("S1_RUNS_EXT", os.path.join(ROOT, "results", "runs_ext"))


def causal_conv(x, k):
    """x (B, L, C), k (C, K) impulse response with k[:, 0] at lag 0 -> y_t = sum_l k[:, l] x_{t-l}"""
    B, L, C = x.shape
    K = k.shape[1]
    w = k.flip(1).unsqueeze(1)                                    # (C, 1, K), last tap = lag 0
    y = F.conv1d(F.pad(x.transpose(1, 2), (K - 1, 0)), w, groups=C)
    return y[..., -L:].transpose(1, 2)


def lti_kernel(m, L):
    A = -torch.exp(m.A_log.float())                               # (di, N)
    dt = F.softplus(m.dt)                                          # (di,)
    l = torch.arange(L, dtype=torch.float32)
    decay = torch.exp(dt[:, None, None] * A[:, :, None] * l)       # (di, N, L)
    k = torch.einsum("n,cnl->cl", m.Cp * m.Bp, decay) * dt[:, None]
    k[:, 0] += m.D
    return k


def lti_conv_forward(self, x, mask):
    """s1_lib.SSM (selective=False) with the scan replaced by a precomputed convolution"""
    Ln = x.shape[1]
    xi, z = self.in_proj(x).chunk(2, -1)
    xi = xi * mask
    xi = F.silu(self.conv(xi.transpose(1, 2))[..., :Ln].transpose(1, 2)) * mask
    if getattr(self, "_k", None) is None or self._k.shape[1] < Ln:
        self._k = lti_kernel(self, max(Ln, S.L))
    y = causal_conv(xi, self._k[:, :Ln])
    return self.out_proj(y * F.silu(z))


def ema_conv_forward(self, x, mask):
    Ln = x.shape[1]
    if getattr(self, "_k", None) is None or self._k.shape[1] < Ln:
        a = torch.sigmoid(self.w)
        l = torch.arange(max(Ln, S.L), dtype=torch.float32)
        self._k = (1 - a)[:, None] * a[:, None] ** l
    return causal_conv(x * mask, self._k[:, :Ln])


def with_conv(model, kind):
    for m in model.mix:
        m.forward = (lti_conv_forward if kind == "lti" else ema_conv_forward).__get__(m)
    return model


def timing(model, data, bs, n_users, reps=3):
    us = data["test"][0][:n_users]
    rows = [(data["seqs"][u] + [data["vmap"][u]])[-S.L:] for u in us]
    E = model.item.weight[1:]
    with torch.no_grad():
        def run():
            for a in range(0, len(rows), bs):
                h = model(S.pad_left(rows[a:a + bs], S.L))[:, -1]
                (h @ E.T).topk(10, dim=1)
        run()
        t = []
        for _ in range(reps):
            t0 = time.perf_counter(); run(); t.append(time.perf_counter() - t0)
    return float(np.median(t)) / len(rows) * 1000.0


out = {}
torch.manual_seed(0)
for ds in ("sports", "ml1m"):
    data = X.load(ds)
    # 1. equivalence of the convolution form (random weights, ordered test histories)
    rows = [(data["seqs"][u] + [data["vmap"][u]])[-S.L:] for u in data["test"][0][:256]]
    seq = S.pad_left(rows, S.L)
    for kind in ("lti", "ema"):
        torch.manual_seed(1)
        a = S.Seq(data["nI"], kind).eval()
        if kind == "lti":                                          # non-trivial B, C so that the kernel matters
            for m in a.mix:
                m.dt.data = torch.log(torch.expm1(torch.rand_like(m.dt) * 0.3 + 0.01))
        b = S.Seq(data["nI"], kind).eval(); b.load_state_dict(a.state_dict()); with_conv(b, kind)
        with torch.no_grad():
            diff = (a(seq) - b(seq)).abs().max().item()
        out[f"{ds}|{kind}|conv_max_abs_diff"] = diff
        print(ds, kind, "conv vs recurrence max abs diff", diff, flush=True)
    # 2. CPU timing
    for kind in ("last", "mean", "ema", "ema_conv", "lti", "lti_conv", "mamba", "sasrec", "gru"):
        base = kind.replace("_conv", "")
        model = S.Seq(data["nI"], base).eval()
        if kind.endswith("_conv"):
            with_conv(model, base)
        r = {}
        for bs, n in ((1, 200), (256, 1024)):
            r[f"bs{bs}"] = timing(model, data, bs, n)
        out[f"{ds}|{kind}"] = r
        print(ds, kind, {k: round(v, 3) for k, v in r.items()}, "ms/user", flush=True)
out["threads"] = torch.get_num_threads()
json.dump(out, open(f"{RX}/cpu_deploy.json", "w"), indent=1)
