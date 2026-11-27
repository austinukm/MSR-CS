"""S1 additions after the frozen protocol (started 2026-10-21). s1_lib.py is NOT modified; this module reuses it.

What is new (all reported in the paper as analyses added after the protocol):
  * tie-randomised splits: within a user, interactions with equal timestamps are put in random order
    (fixed seed) before the leave-one-out split; in the original files equal-day ties keep the source
    order, which on the Amazon files is mostly increasing item id.
  * placebos with per-user ranks: permute the whole history, permute all but the most recent item,
    drop the most recent item, keep only the most recent item.
  * 'm4r': Mamba4Rec exactly as published (official mamba_ssm.Mamba, one layer without a residual
    around the Mamba block, d_state 32, LayerNorm eps 1e-12, RecBole initialisation), used as a reference.
  * chunked training for the context-length sweep: every training interaction is a target exactly
    once; each user's history is cut into consecutive windows of L+1 items (overlapping by one item).
  * optional checkpoint saving, so mechanism analyses can be run later without retraining.
Training, loss, evaluation and early stopping are otherwise the same as s1_lib.train / s1_lib.evaluate.
"""
import os, time, json
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import s1_lib as S

EXT_DATA = S.DATA                                      # randomised copies: <DATA>/<dataset>_tr/, _ds/, _gt/
for _ds in ("baby", "sports", "clothing", "elec"):
    S.PATHS[f"{_ds}_tr"] = f"{EXT_DATA}/{_ds}_tr"
TIE_SEED = 20261021
S.PATHS["ml20m"] = os.path.join(S.DATA, "ml20m")      # second long-history dataset (data/prep_ml20m.py)
S.MAXLEN["ml20m"] = 200


def make_tie_random(ds):
    """Write a copy of the split of `ds` in which equal-timestamp interactions are randomly ordered."""
    src, dst = S.PATHS[ds], S.PATHS[f"{ds}_tr"]
    if os.path.exists(f"{dst}/test.csv"):
        return dst
    r = pd.concat([pd.read_csv(f"{src}/{s}.csv") for s in ("train", "val", "test")], ignore_index=True)
    r["k"] = np.random.default_rng(TIE_SEED).random(len(r))
    r = r.sort_values(["user_id", "timestamp", "k"]).reset_index(drop=True)
    r["rk"] = r.groupby("user_id").cumcount(ascending=False)
    os.makedirs(dst, exist_ok=True)
    cols = ["user_id", "item_id", "rating", "timestamp"]
    for name, m in (("test", r.rk == 0), ("val", r.rk == 1), ("train", r.rk >= 2)):
        r[m][cols].to_csv(f"{dst}/{name}.csv.tmp", index=False, lineterminator="\n")
        os.replace(f"{dst}/{name}.csv.tmp", f"{dst}/{name}.csv")
    return dst


S.PATHS["kuairec"] = os.path.join(S.DATA, "kuairec")  # long, non-movie (data/prep_kuairec.py)
S.MAXLEN["kuairec"] = 200
S.PATHS["lastfm"] = os.path.join(S.DATA, "lastfm")    # first listens (data/prep_lastfm1k.py)
S.MAXLEN["lastfm"] = 200
for _ds in ("ml1m", "ml20m"):                                   # within-day shuffled MovieLens (rating-session order)
    S.PATHS[f"{_ds}_ds"] = f"{EXT_DATA}/{_ds}_ds"
    S.MAXLEN[f"{_ds}_ds"] = 200


def make_day_shuffle(ds):
    """Copy of the split of `ds` in which the interactions of a user on the same calendar day (UTC) are put in random
    order (fixed seed) before the leave-one-out split. Order across days is kept. On MovieLens, most ratings of a
    user fall on few days, so this removes the order of rating sessions; on the Amazon files (day resolution) it is
    the same as make_tie_random.
    Every timestamp is set to the start of its day: the loader orders a history by (timestamp, file row), so the
    random order within a day survives only if the interactions of a day share one timestamp. (Version 1 of this
    function, 10-23 morning, kept the original seconds; the loader then restored the original order of the training
    histories, and only the validation and test targets were randomised. Its runs were withdrawn.)"""
    src, dst = S.PATHS[ds], S.PATHS[f"{ds}_ds"]
    if os.path.exists(f"{dst}/test.csv"):
        return dst
    r = pd.concat([pd.read_csv(f"{src}/{s}.csv") for s in ("train", "val", "test")], ignore_index=True)
    r["day"] = r.timestamp // 86400
    r["k"] = np.random.default_rng(TIE_SEED).random(len(r))
    r = r.sort_values(["user_id", "day", "k"]).reset_index(drop=True)
    r["timestamp"] = r.day * 86400
    r["rk"] = r.groupby("user_id").cumcount(ascending=False)
    # the loader's order (user, timestamp, file row) must reproduce the shuffled order
    tr = r[r.rk >= 2].reset_index(drop=True)
    assert (np.lexsort((np.arange(len(tr)), tr.timestamp.values, tr.user_id.values)) == np.arange(len(tr))).all()
    os.makedirs(dst, exist_ok=True)
    cols = ["user_id", "item_id", "rating", "timestamp"]
    for name, m in (("test", r.rk == 0), ("val", r.rk == 1), ("train", r.rk >= 2)):
        r[m][cols].to_csv(f"{dst}/{name}.csv.tmp", index=False, lineterminator="\n")
        os.replace(f"{dst}/{name}.csv.tmp", f"{dst}/{name}.csv")
    return dst


GT_Q = 0.9                                                       # share of all interactions before the global cutoff
for _ds in ("ml1m", "sports"):                                  # global temporal split (IPM revision)
    S.PATHS[f"{_ds}_gt"] = f"{EXT_DATA}/{_ds}_gt"
    S.MAXLEN[f"{_ds}_gt"] = S.MAXLEN.get(_ds, 50)


def make_global_split(ds, q=GT_Q):
    """Copy of `ds` split at one global time point T (the q-quantile of all timestamps) instead of leave-one-out.
    Every user's history keeps the order used by the leave-one-out split (training rows by timestamp and file row,
    then the validation item, then the test item). Interactions before T: the last one of a user is the validation
    target and the earlier ones are training rows (users with one interaction before T are dropped). Test users are
    the users with an interaction at or after T, at least three before it, and a first item after T that occurs in the
    training rows; their test target is that first item, predicted from everything before T. Nothing at or after T
    is trained on or used as validation, so no test interaction precedes a training interaction."""
    src, dst = S.PATHS[ds], S.PATHS[f"{ds}_gt"]
    if os.path.exists(f"{dst}/test.csv"):
        return dst
    parts = []
    for o, s in enumerate(("train", "val", "test")):
        x = pd.read_csv(f"{src}/{s}.csv"); x["part"] = o; x["row"] = np.arange(len(x)); parts.append(x)
    r = pd.concat(parts, ignore_index=True)
    r = r.sort_values(["user_id", "part", "timestamp", "row"], kind="stable").reset_index(drop=True)
    T = float(np.quantile(r.timestamp.values, q))
    pre, post = r[r.timestamp < T].copy(), r[r.timestamp >= T].copy()
    # every user's history must already be in time order (the leave-one-out order is chronological)
    assert (r.groupby("user_id").timestamp.diff().fillna(0) >= 0).all()
    pre["rk"] = pre.groupby("user_id").cumcount(ascending=False)
    npre = pre.groupby("user_id").size()
    pre = pre[pre.user_id.map(npre) >= 2]
    val, train = pre[pre.rk == 0], pre[pre.rk >= 1]
    first = post.groupby("user_id").head(1)
    first = first[first.user_id.map(npre).fillna(0) >= 3]
    n_cand = len(first)
    first = first[first.item_id.isin(set(train.item_id))]
    seen = set(zip(pre.user_id, pre.item_id))                   # a repeat would be masked out by the seen filter
    first = first[[(u, i) not in seen for u, i in zip(first.user_id, first.item_id)]]
    cols = ["user_id", "item_id", "rating", "timestamp"]
    train = train.reset_index(drop=True)
    # the loader orders a history by (timestamp, file row): it must reproduce the order written here
    assert (np.lexsort((np.arange(len(train)), train.timestamp.values, train.user_id.values)) == np.arange(len(train))).all()
    os.makedirs(dst, exist_ok=True)
    for name, x in (("test", first), ("val", val), ("train", train)):
        x[cols].to_csv(f"{dst}/{name}.csv.tmp", index=False, lineterminator="\n")
        os.replace(f"{dst}/{name}.csv.tmp", f"{dst}/{name}.csv")
    info = dict(cutoff=T, q=q, train=len(train), val=len(val), test=len(first), test_candidates=n_cand,
                test_dropped_unseen_item=n_cand - len(first), users=int(pre.user_id.nunique()))
    json.dump(info, open(f"{dst}/split_info.json", "w"), indent=1)
    return dst


def load(ds, L=None):
    """s1_lib.load_ds plus an optional override of the maximum input length (context-length sweep). Datasets with
    several test points per user (tests.csv, Last.fm-1K) get data['eval_data'] for the test evaluation."""
    data = S.load_ds(ds)
    if L is not None:
        S.L = int(L); data["L"] = int(L)
    if os.path.exists(f"{S.PATHS[ds]}/tests.csv"):
        data["eval_data"] = multi_eval_data(data, S.PATHS[ds])
    return data


def multi_eval_data(data, path):
    """One pseudo-user per (user, test point k): history = training sequence + validation item + test items before k,
    target = test item k, masked items = the whole history. Training and validation use only the real users."""
    import scipy.sparse as sp
    tr, va, te = (pd.read_csv(f"{path}/{s}.csv") for s in ("train", "val", "test"))
    users = np.unique(np.concatenate([x.user_id.values for x in (tr, va, te)]))   # the index of s1_lib.load_ds
    items = np.unique(np.concatenate([x.item_id.values for x in (tr, va, te)]))
    um = pd.Series(np.arange(len(users)), index=users); im = pd.Series(np.arange(1, len(items) + 1), index=items)
    tp = pd.read_csv(f"{path}/tests.csv").sort_values(["user_id", "k"], kind="stable")
    tu, ti = um[tp.user_id.values].values, im[tp.item_id.values].values
    Lmax = data["L"]
    seqs, vmap, eu, ei, base, ru, ri = [], {}, [], [], [], [], []
    for u in np.unique(tu):
        hist = list(data["seqs"][u]) + [data["vmap"][u]]
        tg = [int(x) for x in ti[tu == u]]
        for k, t in enumerate(tg):
            h = hist + tg[:k]
            p = len(eu)
            seqs.append(h[-Lmax:-1]); vmap[p] = h[-1]                  # the model sees the last L items of h
            eu.append(p); ei.append(t); base.append(u)
            ru.append(np.full(len(h), p, np.int64)); ri.append(np.asarray(h, np.int64) - 1)
    ru, ri = np.concatenate(ru), np.concatenate(ri)
    seen = sp.csr_matrix((np.ones(len(ru), np.float32), (ru, ri)), shape=(len(eu), data["nI"])); seen.data[:] = 1
    return dict(name=data["name"] + "_points", nI=data["nI"], L=Lmax, seqs=seqs, vmap=vmap,
                test=(np.asarray(eu), np.asarray(ei)), seen_test=seen, seen_val=seen, pop=data["pop"],
                base_user=np.asarray(base))


# ------------------------------------------------------------------ Mamba4Rec as published
class FFN4R(nn.Module):
    def __init__(self, d, drop):
        super().__init__()
        self.w_1, self.w_2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.drop, self.LayerNorm = nn.Dropout(drop), nn.LayerNorm(d, eps=1e-12)

    def forward(self, x):
        h = self.drop(self.w_2(self.drop(F.gelu(self.w_1(x)))))
        return self.LayerNorm(h + x)


class M4R(nn.Module):
    """Mamba4Rec (Liu et al. 2024), github.com/chengkai-liu/Mamba4Rec, mamba4rec.py and config.yaml:
    embedding -> dropout -> LN -> num_layers x [Mamba -> dropout -> LN (residual only if num_layers > 1) -> FFN]."""
    def __init__(self, nI, d=64, drop=0.2, layers=1, d_state=32):
        super().__init__()
        from mamba_ssm import Mamba
        self.kind, self.layers = "m4r", layers
        self.item = nn.Embedding(nI + 1, d, padding_idx=0)
        self.ln0, self.drop = nn.LayerNorm(d, eps=1e-12), nn.Dropout(drop)
        self.mamba = nn.ModuleList(Mamba(d_model=d, d_state=d_state, d_conv=4, expand=2) for _ in range(layers))
        self.ln1 = nn.ModuleList(nn.LayerNorm(d, eps=1e-12) for _ in range(layers))
        self.ffn = nn.ModuleList(FFN4R(d, drop) for _ in range(layers))
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):                     # RecBole / Mamba4Rec initialisation (also resets Mamba's linears)
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_(); module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def forward(self, seq):
        # our pipeline pads on the left; Mamba4Rec (RecBole) pads on the right, so that padding never enters the
        # causal state. Shift to right padding, run, shift back (as for the GRU in s1_lib).
        Ln = seq.shape[1]
        mask = (seq > 0).float().unsqueeze(-1)
        p = (Ln - (seq > 0).sum(1)).unsqueeze(1)
        ar = torch.arange(Ln, device=seq.device).unsqueeze(0)
        sr = torch.gather(seq, 1, (ar + p) % Ln)
        x = self.ln0(self.drop(self.item(sr)))
        for mb, ln, ffn in zip(self.mamba, self.ln1, self.ffn):
            h = mb(x)
            h = ln(self.drop(h)) if self.layers == 1 else ln(self.drop(h) + x)
            x = ffn(h)
        return torch.gather(x, 1, ((ar - p) % Ln).unsqueeze(-1).expand_as(x)) * mask


def ema_scan_forward(self, x, mask):
    """The EMA of s1_lib computed with the mamba_ssm selective-scan kernel (state size 1, step 1, A = log a,
    B = 1 - a, C = 1): h_t = a h_{t-1} + (1 - a) x_t. Padding is on the left and x is zero there, so h stays zero
    until the first real item, as in the loop version."""
    a = torch.sigmoid(self.w).float()
    u = (x * mask).transpose(1, 2).contiguous().float()                        # (B, d, L)
    delta = torch.ones_like(u)
    y = S.selective_scan_fn(u, delta, torch.log(a).unsqueeze(1), (1 - a).unsqueeze(1), torch.ones_like(a).unsqueeze(1),
                            None, delta_softplus=False)
    return y.transpose(1, 2).to(x.dtype)


class GRULN(nn.Module):
    """GRU4Rec reference with layer normalisation on the GRU output (plan S2, E5): the GRU of s1_lib, then LN."""
    def __init__(self, nI, d=64, drop=0.2):
        super().__init__()
        self.kind = "gru_ln"
        self.base = S.Seq(nI, "gru", d=d, drop=drop)
        self.item = self.base.item
        self.ln_out = nn.LayerNorm(d)

    def forward(self, seq):
        mask = (seq > 0).float().unsqueeze(-1)
        return self.ln_out(self.base(seq)) * mask


class Mamba2Mixer(nn.Module):
    """Official mamba_ssm Mamba2 block (state space duality, as in SSD4Rec) used as the sequence mixer of the shared
    wrapper (plan S2, E9): state size 16, 4 heads of size 32, expand 2. Shifted to right padding like M4R."""
    def __init__(self, d):
        super().__init__()
        from mamba_ssm import Mamba2
        self.m = Mamba2(d_model=d, d_state=16, d_conv=4, expand=2, headdim=32)

    def forward(self, x, mask):
        Ln = x.shape[1]
        p = (Ln - mask.squeeze(-1).sum(1).long()).unsqueeze(1)
        ar = torch.arange(Ln, device=x.device).unsqueeze(0)
        idx = ((ar + p) % Ln).unsqueeze(-1).expand_as(x)
        y = self.m(torch.gather(x * mask, 1, idx).contiguous())
        return torch.gather(y, 1, ((ar - p) % Ln).unsqueeze(-1).expand_as(y)) * mask


def build(kind, nI, d=64, drop=0.2, blocks=2):
    """kinds: the s1_lib mixers, 'm4r', 'gru_ln', 'lti_n1' / 'lti_c1' / 'lti_n1c1' = the LTI mixer with state size 1,
    convolution width 1, or both, 'ema_w<v>' = EMA with decay parameter initialised to w = v
    (s1_lib uses w = 1, a = sigmoid(1) = 0.73) computed with the scan kernel, and '<mamba|lti>_dtx<f>' = the SSM
    mixer with its step-size initialisation range [1e-3, 1e-1] multiplied by f."""
    if kind == "m4r":
        return M4R(nI, d=d, drop=drop)
    if kind == "gru_ln":
        return GRULN(nI, d=d, drop=drop)
    if kind == "sasrec_p02":                     # plan S2 sec. 11: positional embeddings N(0, 0.02) as in RecBole;
        model = S.Seq(nI, "sasrec", d=d, blocks=blocks, drop=drop)   # s1_lib keeps the nn.Embedding default N(0, 1). model.kind stays
        nn.init.normal_(model.pos.weight, std=0.02)   # "sasrec": the wrapper adds the positions only for that kind
        return model
    if kind == "sasrec_nopos":                   # SASRec without positional information (positions fixed at zero):
        model = S.Seq(nI, "sasrec", d=d, blocks=blocks, drop=drop)   # attention over the history set plus the causal mask
        with torch.no_grad():
            model.pos.weight.zero_()
        model.pos.weight.requires_grad_(False)
        return model
    if kind == "mamba_1b":                                       # one block (plan S2, E4: exact hidden attention)
        model = S.Seq(nI, "mamba", d=d, blocks=1, drop=drop)
        model.kind = "mamba_1b"
        return model
    if kind == "mamba2":
        model = S.Seq(nI, "mean", d=d, blocks=blocks, drop=drop)               # the shared wrapper; mixers replaced below
        model.kind = "mamba2"
        model.mix = nn.ModuleList(Mamba2Mixer(d) for _ in range(len(model.mix)))
        return model
    if "_dtx" in kind:
        base, f = kind.split("_dtx"); f = float(f)
        model = S.Seq(nI, base, d=d, blocks=blocks, drop=drop)
        model.kind = kind
        for m in model.mix:
            dt = torch.exp(torch.rand(m.di) * (np.log(0.1 * f) - np.log(0.001 * f)) + np.log(0.001 * f))
            inv = dt + torch.log(-torch.expm1(-dt))
            with torch.no_grad():
                (m.dt_proj.bias if m.selective else m.dt).copy_(inv)
        return model
    if kind in ("lti_n1", "lti_c1", "lti_n1c1"):                  # IPM revision: factorial ablation of the time-invariant
        model = S.Seq(nI, "mean", d=d, blocks=blocks, drop=drop)    # block; the shared wrapper, mixers replaced below.
        model.kind = kind                                           # n1: state size 1 per channel instead of 16;
        N, c = (1 if "n1" in kind else 16), (1 if "c1" in kind else 4)   # c1: convolution width 1 (no temporal mixing)
        model.mix = nn.ModuleList(S.SSM(d, False, d_state=N, d_conv=c) for _ in range(len(model.mix)))
        return model
    if kind.startswith("ema_w"):
        model = S.Seq(nI, "ema", d=d, blocks=blocks, drop=drop)
        model.kind = kind
        for m in model.mix:
            m.w.data.fill_(float(kind[5:]))
            if S.DEV.type == "cuda" and S.selective_scan_fn is not None:
                m.forward = ema_scan_forward.__get__(m)
        return model
    return S.Seq(nI, kind, d=d, blocks=blocks, drop=drop)


# ------------------------------------------------------------------ evaluation with per-user placebo ranks
VARIANTS = (None, "shuffle", "shuffle_but_last", "droplast", "last_only")


def ranks_ext(model, data, split="test", variant=None, bs=None):
    """Copy of s1_lib._ranks with two more variants; 'shuffle' and 'droplast' are identical to s1_lib."""
    bs = bs or int(os.environ.get("S1_EVAL_BS", min(1024, max(128, int(3e7 // data["nI"])))))
    model.eval()
    E = model.item.weight[1:]
    us, ts = data[split]
    seen = data["seen_val"] if split == "val" else data["seen_test"]
    hist = [data["seqs"][u] + ([data["vmap"][u]] if split == "test" else []) for u in us]
    if variant == "droplast":
        hist = [h[:-1] if len(h) > 1 else h for h in hist]
    elif variant == "last_only":
        hist = [h[-1:] for h in hist]
    order = np.argsort([min(len(h), S.L) for h in hist], kind="stable")
    rng = np.random.default_rng(12345)
    ranks = np.zeros(len(us), np.int64)
    with torch.no_grad():
        for a in range(0, len(us), bs):
            idx = order[a:a + bs]
            rows = [hist[k][-S.L:] for k in idx]
            if variant == "shuffle":
                rows = [list(rng.permutation(r)) for r in rows]
            elif variant == "shuffle_but_last":
                rows = [list(rng.permutation(r[:-1])) + [r[-1]] for r in rows]
            h = model(S.pad_left(rows).to(S.DEV))[:, -1]
            s = torch.nan_to_num(h @ E.T, nan=-float("inf"))
            sub = seen[us[idx]]
            rr = torch.as_tensor(np.repeat(np.arange(len(idx)), np.diff(sub.indptr)), device=S.DEV)
            s[rr, torch.as_tensor(sub.indices, device=S.DEV, dtype=torch.long)] = -float("inf")
            t = torch.as_tensor(ts[idx] - 1, device=S.DEV)
            tg = s[torch.arange(len(idx), device=S.DEV), t]
            ranks[idx] = ((s >= tg[:, None]).sum(1) - 1).cpu().numpy()
    return ranks, hist


def evaluate_ext(model, data):
    """Test metrics (same keys as s1_lib.evaluate(full=True)) plus all placebo variants; returns (res, rank arrays)."""
    arrs = {}
    for v in VARIANTS:
        r, hist = ranks_ext(model, data, "test", v)
        arrs["clean" if v is None else v] = r.astype(np.int32)
        if v is None:
            hist0 = hist
    r = arrs["clean"]
    res = S.metrics(r)
    pop = data["pop"][data["test"][1] - 1]
    res["by_pop"] = {nm: S.metrics(r[m]) | {"n": int(m.sum())} for nm, m in
                     (("cold", pop <= 5), ("mid", (pop > 5) & (pop <= 20)), ("head", pop > 20))}
    ln = np.array([len(h) for h in hist0])
    q = np.quantile(ln, [1 / 3, 2 / 3])
    res["by_len"] = {nm: S.metrics(r[m]) | {"n": int(m.sum())} for nm, m in
                     (("short", ln <= q[0]), ("medium", (ln > q[0]) & (ln <= q[1])), ("long", ln > q[1]))}
    res["len_cuts"] = q.tolist()
    for v in VARIANTS[1:]:
        res[f"placebo_{v}"] = S.metrics(arrs[v])
    return res, arrs


# ------------------------------------------------------------------ training (s1_lib.train + chunking + m4r)
def train_ext(data, kind, seed=0, lr=1e-3, drop=0.2, bs=256, max_epochs=200, eval_every=2, patience=5, log=None,
              d=64, shuffle_train=False, chunked=False, resume=None, blocks=2, loss="ce", wd=0.0):
    """resume: optional path of a checkpoint written at every validation (model, optimizer, best state, and the
    numpy/torch random states); after a crash, training continues from it with the same random sequence."""
    max_epochs = int(os.environ.get("S1_MAXEP", max_epochs))
    duty = float(os.environ.get("S1_DUTY", "0"))
    L = S.L
    torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
    model = build(kind, data["nI"], d=d, drop=drop, blocks=blocks).to(S.DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)   # wd > 0 only in the asymmetric-tuning check
    if chunked:                                   # every training interaction is a target exactly once
        rows_all = []
        for s in data["seqs"]:
            e = len(s)
            while e >= 2:
                rows_all.append(s[max(0, e - L - 1):e]); e -= L
    else:                                         # s1_lib: the most recent L+1 training interactions of every user
        rows_all = [s[-(L + 1):] for s in data["seqs"] if len(s) >= 2]
    idx_all = np.arange(len(rows_all))
    lens = np.array([len(r) for r in rows_all])
    best, bad, ep_times, start_ep, elapsed, resumed = (-1.0, None, 0), 0, [], 1, 0.0, 0
    if resume and os.path.exists(resume):
        try:
            ck = torch.load(resume, map_location=S.DEV, weights_only=False)
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
            rng.bit_generator.state = ck["rng"]
            torch.set_rng_state(ck["torch_rng"].cpu())
            if S.DEV.type == "cuda" and ck.get("cuda_rng") is not None:
                torch.cuda.set_rng_state_all([t.cpu() for t in ck["cuda_rng"]])
            best = (ck["best_v"], ck["best_state"], ck["best_ep"])
            bad, ep_times, elapsed, start_ep, resumed = ck["bad"], ck["ep_times"], ck["elapsed"], ck["ep"] + 1, ck["ep"]
        except Exception as e:                        # unreadable (crash while writing): start over
            print(f"resume file unreadable ({str(e)[:80]}); starting over", flush=True)
            os.remove(resume)
    t0 = time.time() - elapsed
    ep = start_ep - 1
    for ep in range(start_ep, max_epochs + 1):
        model.train(); te = time.time()
        perm = rng.permutation(idx_all)
        batches = []
        for a in range(0, len(perm), bs * 50):
            ch = perm[a:a + bs * 50]
            ch = ch[np.argsort(lens[ch], kind="stable")]
            batches += [ch[b:b + bs] for b in range(0, len(ch), bs)]
        paused = 0.0
        for bi in rng.permutation(len(batches)):
            tb = time.time()
            rows = [rows_all[k] for k in batches[bi]]
            if shuffle_train:
                rows = [list(rng.permutation(r)) for r in rows]
            full = S.pad_left(rows, None, L + 1).to(S.DEV)
            inp, tgt = full[:, :-1], full[:, 1:]
            h = model(inp)
            m = (tgt > 0) & (inp > 0)
            hm, tm = h[m], tgt[m] - 1
            n, W = len(tm), model.item.weight[1:]
            chunk = max(256, int(S.CE_ELEMS // data["nI"]))
            opt.zero_grad()
            if loss == "bce":                            # one uniformly sampled negative per target (original SASRec)
                neg = torch.randint(0, data["nI"], tm.shape, device=tm.device)
                ps, ns = (hm * W[tm]).sum(-1), (hm * W[neg]).sum(-1)
                (F.binary_cross_entropy_with_logits(ps, torch.ones_like(ps)) +
                 F.binary_cross_entropy_with_logits(ns, torch.zeros_like(ns))).backward()
            elif n <= chunk:
                F.cross_entropy(hm @ W.T, tm).backward()
            else:
                hd = hm.detach().requires_grad_()
                for a in range(0, n, chunk):
                    (F.cross_entropy(hd[a:a + chunk] @ W.T, tm[a:a + chunk], reduction="sum") / n).backward()
                hm.backward(hd.grad)
            opt.step()
            if duty > 0:
                if S.DEV.type == "cuda":
                    torch.cuda.synchronize()
                pz = (time.time() - tb) * duty
                time.sleep(pz); paused += pz
        ep_times.append(time.time() - te - paused)
        if ep % eval_every == 0:
            v = S.evaluate(model, data, "val")["NDCG@10"]
            if log:
                log(f"    ep{ep} val NDCG@10={v:.4f} ({time.time() - t0:.0f}s)")
            if v > best[0]:
                best = (v, {k: t.detach().clone() for k, t in model.state_dict().items()}, ep); bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
            if resume:                                # checkpoint for crash recovery (atomic write)
                ck = dict(ep=ep, model=model.state_dict(), opt=opt.state_dict(), rng=rng.bit_generator.state,
                          torch_rng=torch.get_rng_state(),
                          cuda_rng=torch.cuda.get_rng_state_all() if S.DEV.type == "cuda" else None,
                          best_v=best[0], best_state=best[1], best_ep=best[2], bad=bad, ep_times=ep_times,
                          elapsed=time.time() - t0)
                torch.save(ck, resume + ".tmp"); os.replace(resume + ".tmp", resume)
    model.load_state_dict(best[1])
    info = dict(best_ep=best[2], val_ndcg10=best[0], epochs_run=ep, train_s=time.time() - t0,
                sec_per_epoch=float(np.mean(ep_times)), params=sum(p.numel() for p in model.parameters()),
                n_train_seqs=len(rows_all), n_targets=int(sum(max(0, l - 1) for l in lens)))
    if resumed:
        info["resumed_after_epoch"] = resumed
    return model, info


# ------------------------------------------------------------------ synthetic capability tasks (plan S2, E3)
def make_synth(task, N=500, U=6000, T=50, data_seed=0):
    """Generator of plan S2 appendix C (same random-number order); also returns the true transition tables."""
    rng = np.random.RandomState(data_seed)
    streams, vt, tt, truth = [], [], [], {}
    if task in ("markov1", "markov2"):
        H = N + 1 if task == "markov1" else 3000
        succ = rng.randint(1, N + 1, (H, 4)); w = rng.dirichlet(np.ones(4), H)
        idx = (lambda a, b: b) if task == "markov1" else (lambda a, b: (a * 1009 + b * 31) % H)
        truth = dict(succ=succ, w=w, idx=idx)

        def step(a, b):
            k = idx(a, b)
            return succ[k, rng.choice(4, p=w[k])] if rng.rand() < 0.9 else rng.randint(1, N + 1)
        for u in range(U):
            s = list(rng.randint(1, N + 1, 2))
            while len(s) < T + 2:
                s.append(step(s[-2], s[-1]))
            streams.append(s[:T]); vt.append(s[T]); tt.append(s[T + 1])
    elif task == "period":
        for u in range(U):
            st = rng.choice(np.arange(1, N + 1), 3, replace=False); per = [5, 7, 9]
            ph = [T % 5, (T + 1) % 7, rng.randint(9)]          # staple 0 due at T, staple 1 due at T+1
            s = []
            for t in range(T + 2):
                due = [k for k in range(3) if t % per[k] == ph[k]]
                if t == T: due = [0]
                if t == T + 1: due = [1]
                s.append(st[due[0]] if due else rng.randint(1, N + 1))
            streams.append(s[:T]); vt.append(s[T]); tt.append(s[T + 1])
    return streams, np.array(vt), np.array(tt), truth


def synth_data(task, N=500):
    """data dict in the s1_lib format; NO history masking (repeats are part of the tasks); sets S.L = 50"""
    import scipy.sparse as sp
    streams, vt, tt, _ = make_synth(task, N=N)
    seqs = [[int(x) for x in s] for s in streams]; nU = len(seqs); us = np.arange(nU)
    empty = sp.csr_matrix((nU, N), dtype=np.float32)
    pop = np.bincount(np.concatenate(seqs), minlength=N + 1)[1:]
    S.L = 50
    return dict(name=f"syn_{task}", nU=nU, nI=N, L=50, seqs=seqs, val=(us, vt), test=(us, tt),
                vmap=dict(zip(us.tolist(), vt.tolist())), seen_val=empty, seen_test=empty, pop=pop)


def mech_stats(model):
    """Small mechanism summary stored with every run: learned EMA decays per block."""
    out = {}
    if str(getattr(model, "kind", "")).startswith("ema"):
        out["ema_decay"] = [torch.sigmoid(m.w).detach().cpu().tolist() for m in model.mix]
    return out
