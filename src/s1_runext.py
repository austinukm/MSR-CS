"""S1 additional experiments after the protocol (2026-10-21), one CUDA process, skip-if-exists.

Results go to runs_ext/ (the confirmatory runs in runs/ are only read, never written):
  runs_ext/<phase>_<dataset>_<model>_<cfg>_s<seed>.json   metrics, config, timing
  runs_ext/ranks/<same name>.npz                          per-user test ranks: clean + 4 placebos
  runs_ext/ckpt/<same name>.pt                            model weights (selected phases)
Steps, in priority order:
  1 ckpt     main configurations, 7 mixers x 4 datasets x seeds 0-2, with checkpoints and placebo ranks
  2 ties     tie-randomised Amazon splits, 7 mixers x seeds 0-2, main configurations
  3 m4r      Mamba4Rec as published: tuning on the main grid, then seeds 0-4
  4 tune     learning rate 3e-4 added to the grid (both dropouts), all mixers incl. m4r
  5 finalx   seeds 0-4 wherever the wider grid selects a different configuration
  6 ctx      MovieLens-1M context-length sweep with chunked training, L in {5,10,20,50,100,200}
  7 tune128  d = 128 on Sports and ML-1M, full wider grid; then seeds 0-4 at the selected configuration
Usage: python -u s1_runext.py [step ...]      (default: all steps)
"""
import os, sys, json, time, itertools, datetime
import numpy as np, torch
import s1_lib as S
import s1_ext as X


def release():
    """Return cached GPU memory to the driver, unless S1_KEEP_CACHE=1 (10-23: the blue screens cluster at run
    boundaries, where memory was freed and re-allocated; with the cache kept, memory is allocated once per process)."""
    if S.DEV.type == "cuda" and os.environ.get("S1_KEEP_CACHE", "0") != "1":
        torch.cuda.empty_cache()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
RUNS0 = os.environ.get("S1_RUNS", os.path.join(ROOT, "results", "runs"))
RX = os.environ.get("S1_RUNS_EXT", os.path.join(ROOT, "results", "runs_ext"))
for sub in ("", "ranks", "ckpt"):
    os.makedirs(f"{RX}/{sub}", exist_ok=True)
LOG = f"{RX}/queue_ext.log"
GRID0 = [(1e-3, 0.2), (1e-3, 0.5), (3e-3, 0.2), (3e-3, 0.5)]           # protocol grid
GRIDX = GRID0 + [(3e-4, 0.2), (3e-4, 0.5)]                            # wider grid (added)
MAIN = ["last", "mean", "ema", "lti", "mamba", "sasrec", "gru"]
FIVE = ["mean", "ema", "lti", "mamba", "sasrec"]
DS4 = ["baby", "sports", "clothing", "ml1m"]
AMZ = ["baby", "sports", "clothing"]


def log(msg):
    with open(LOG, "a") as f:
        f.write(f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {msg}\n")
    print(msg, flush=True)


def ok(p):
    try:
        json.load(open(p)); return True
    except Exception:
        return False


def cfg(lr, dr):
    return f"lr{lr:g}_dr{dr:g}"


def tune_val(ds, kind, lr, dr, d=64):
    """validation NDCG@10 of the seed-0 run with this configuration, from runs/ or runs_ext/ (None if missing)"""
    cands = []
    if d == 64:
        cands = [f"{RUNS0}/tune_{ds}_{kind}_{cfg(lr, dr)}_s0.json", f"{RX}/tune_{ds}_{kind}_{cfg(lr, dr)}_s0.json"]
    else:
        cands = [f"{RX}/tune{d}_{ds}_{kind}_{cfg(lr, dr)}_s0.json", f"{RUNS0}/dim{d}_{ds}_{kind}_{cfg(lr, dr)}_s0.json",
                 f"{RX}/dim{d}_{ds}_{kind}_{cfg(lr, dr)}_s0.json"]
    for p in cands:
        if os.path.exists(p) and ok(p):
            return json.load(open(p))["val"]["NDCG@10"]
    return None


def best(ds, kind, grid, d=64):
    b = None
    for lr, dr in grid:
        v = tune_val(ds, kind, lr, dr, d)
        if v is not None and (b is None or v > b[0]):
            b = (v, lr, dr)
    return b


def run(data, kind, lr, dr, seed, phase, d=64, chunked=False, ckpt=False, bs=None, tag=None, patience=5, max_epochs=200,
        blocks=2, loss="ce", wd=0.0):
    name = f"{phase}_{tag or data['name']}_{kind}_{cfg(lr, dr)}{f'_wd{wd:g}' if wd else ''}_s{seed}"
    p = f"{RX}/{name}.json"
    if os.path.exists(p) and ok(p) and (phase.startswith("tune") or os.path.exists(f"{RX}/ranks/{name}.npz")):
        return json.load(open(p))
    if bs is None:
        bs = 128 if data["name"] in ("ml1m", "elec") else 256
    log(f"  run {name} bs={bs} L={S.L}")
    t0 = time.time()
    if S.DEV.type == "cuda":
        release(); torch.cuda.reset_peak_memory_stats()
    os.makedirs(f"{RX}/resume", exist_ok=True)
    resume = f"{RX}/resume/{name}.pt"                        # crash recovery inside a run (deleted when done)
    if os.path.exists(resume):
        log(f"  resuming {name} from its last validation checkpoint")
    try:
        model, info = X.train_ext(data, kind, seed, lr=lr, drop=dr, bs=bs, d=d, chunked=chunked,
                                  patience=patience, max_epochs=max_epochs, resume=resume, blocks=blocks, loss=loss, wd=wd)
    except torch.cuda.OutOfMemoryError as e:
        log(f"  OUT OF MEMORY under the cap, skipped {name}: {str(e)[:100]}")
        torch.cuda.empty_cache(); return None
    res = {"dataset": data["name"], "model": kind, "lr": lr, "drop": dr, "seed": seed, "phase": phase, "maxlen": S.L,
           "blocks": blocks, "loss": loss, "wd": wd,
           "d": d, "chunked": chunked, "bs": bs, "patience": patience, "max_epochs": max_epochs, **info}
    res["val"] = S.evaluate(model, data, "val")
    ed = data.get("eval_data", data)                     # several test points per user (Last.fm-1K)
    if phase.startswith("tune"):
        res["test"] = S.evaluate(model, ed, "test")
    else:
        res["test"], arrs = X.evaluate_ext(model, ed)
        np.savez_compressed(f"{RX}/ranks/{name}.npz", users=ed["test"][0].astype(np.int32), **arrs)
        res["latency_ms_per_user"] = S.latency(model, data)
        res["mech"] = X.mech_stats(model)
        if ckpt:
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, f"{RX}/ckpt/{name}.pt")
    if S.DEV.type == "cuda":
        res["peak_gpu_mem_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
    del model
    release()
    json.dump(res, open(p + ".tmp", "w")); os.replace(p + ".tmp", p)
    if os.path.exists(resume):
        os.remove(resume)
    log(f"  done {name}: val {res['val']['NDCG@10']:.4f} test {res['test']['NDCG@10']:.4f} ep {info['best_ep']} "
        f"{time.time() - t0:.0f}s")
    return res


def step_ckpt():
    for ds in DS4:
        data = X.load(ds)
        for kind in MAIN:
            b = best(ds, kind, GRID0)
            for s in (0, 1, 2):
                run(data, kind, b[1], b[2], s, "ckpt", ckpt=True)


def step_ties():
    for ds in AMZ:
        X.make_tie_random(ds)
        data = X.load(f"{ds}_tr")
        for kind in MAIN:
            b = best(ds, kind, GRID0)                    # configuration selected on the original split
            for s in (0, 1, 2):
                run(data, kind, b[1], b[2], s, "ties")


def step_m4r():
    for ds in DS4:
        data = X.load(ds)
        for lr, dr in GRID0:
            run(data, "m4r", lr, dr, 0, "tune")
        b = best(ds, "m4r", GRID0)
        for s in range(5):
            run(data, "m4r", b[1], b[2], s, "final", ckpt=True)


def step_tune():
    for ds in DS4:
        data = X.load(ds)
        for kind in MAIN + ["m4r"]:
            for lr, dr in GRIDX[4:]:
                run(data, kind, lr, dr, 0, "tune")


def step_finalx():
    for ds in DS4:
        data = X.load(ds)
        for kind in MAIN + ["m4r"]:
            b0, bx = best(ds, kind, GRID0), best(ds, kind, GRIDX)
            if bx is None or (bx[1], bx[2]) == (b0[1], b0[2]):
                continue
            log(f"  wider grid changes {ds} {kind}: {cfg(b0[1], b0[2])} -> {cfg(bx[1], bx[2])}")
            for s in range(5):
                run(data, kind, bx[1], bx[2], s, "finalx")


CTX_L = [int(x) for x in os.environ.get("S1_CTX_L", "5,10,20,50,100,200").split(",")]


def step_ctx():
    for Lc in CTX_L:
        data = X.load("ml1m", L=Lc)
        bs = max(1, round(128 * 200 / Lc))                # about the same number of target positions per batch
        for kind in FIVE + (["last"] if Lc == 200 else []):
            b = best("ml1m", kind, GRID0)
            for s in (0, 1, 2):
                run(data, kind, b[1], b[2], s, f"ctx{Lc}", chunked=True, bs=bs, ckpt=(Lc in (10, 200)))


def step_tune128():
    for ds in ("sports", "ml1m"):
        data = X.load(ds)
        for kind in FIVE:
            for lr, dr in GRIDX:
                if tune_val(ds, kind, lr, dr, d=128) is None:
                    run(data, kind, lr, dr, 0, "tune128", d=128)
            b = best(ds, kind, GRIDX, d=128)
            for s in range(5):
                p0 = f"{RUNS0}/dim128_{ds}_{kind}_{cfg(b[1], b[2])}_s{s}.json"
                if os.path.exists(p0) and ok(p0):
                    continue                              # this configuration was already run for the d = 128 check
                run(data, kind, b[1], b[2], s, "dim128", d=128)


def step_emainit():
    """EMA decay initialisation w in {-1, 0, 1, 2, 3} (a0 = 0.27, 0.50, 0.73 [main], 0.88, 0.95); scan kernel."""
    for ds in DS4:
        data = X.load(ds)
        b = best(ds, "ema", GRID0)
        for w in (-1, 0, 1, 2, 3):
            for s in (0, 1, 2):
                run(data, f"ema_w{w}", b[1], b[2], s, "emainit")


def step_ml20m():
    """Second long-history dataset (MovieLens-20M, 20% user sample): configurations of MovieLens-1M, batch 128,
    seeds 0-2. The EMA uses the scan kernel (identical function to the loop version, about 4x faster at L = 200)."""
    data = X.load("ml20m")
    for kind in ["last", "mean", "ema", "lti", "mamba", "sasrec"]:
        b = best("ml1m", kind, GRID0)
        k = "ema_w1" if kind == "ema" else kind
        for s in (0, 1, 2):
            run(data, k, b[1], b[2], s, "ml20m", bs=128, ckpt=(s == 0))


def step_gruln():
    """plan S2 E5: GRU4Rec with output layer normalisation; protocol grid at seed 0, then seeds 0-4."""
    for ds in DS4:
        data = X.load(ds)
        for lr, dr in GRID0:
            run(data, "gru_ln", lr, dr, 0, "tune")
        b = best(ds, "gru_ln", GRID0)
        for s in range(5):
            run(data, "gru_ln", b[1], b[2], s, "final")


def step_patience():
    """plan S2 E7: MovieLens-1M with patience 15 validations (30 epochs) and at most 300 epochs; main configurations."""
    data = X.load("ml1m")
    for kind in ["mean", "ema", "lti", "mamba", "sasrec"]:
        b = best("ml1m", kind, GRID0)
        k = "ema_w1" if kind == "ema" else kind
        for s in (0, 1, 2):
            run(data, k, b[1], b[2], s, "patience", patience=15, max_epochs=300)


def step_dtinit():
    """plan S2 E6: step-size initialisation range x0.1 and x10 for both state space mixers (Baby, MovieLens-1M)."""
    for ds in ("baby", "ml1m"):
        data = X.load(ds)
        for base in ("mamba", "lti"):
            b = best(ds, base, GRID0)
            for f in ("0.1", "10"):
                for s in (0, 1, 2):
                    run(data, f"{base}_dtx{f}", b[1], b[2], s, "dtinit")


def step_mamba2():
    """plan S2, E9: Mamba-2 (SSD) mixer in the shared wrapper; protocol grid at seed 0, then seeds 0-4;
    MovieLens-20M with the MovieLens-1M configuration, seeds 0-2."""
    for ds in DS4:
        data = X.load(ds)
        for lr, dr in GRID0:
            run(data, "mamba2", lr, dr, 0, "tune")
        b = best(ds, "mamba2", GRID0)
        for s in range(5):
            run(data, "mamba2", b[1], b[2], s, "final", ckpt=(s < 3))
    b = best("ml1m", "mamba2", GRID0)
    data = X.load("ml20m")
    for s in (0, 1, 2):
        run(data, "mamba2", b[1], b[2], s, "ml20m", bs=128)


def step_explain():
    """plan S2, E4: one-block Mamba (configuration of the dataset's two-block Mamba; ML-20M: that of ML-1M),
    seeds 0-2, checkpoints saved; then explanation faithfulness on 1,000 test users (e4_explain.py)."""
    import e4_explain as E4
    for ds in ("baby", "sports", "clothing", "ml1m", "ml20m"):
        data = X.load(ds)
        b = best("ml1m" if ds == "ml20m" else ds, "mamba", GRID0)
        for s in (0, 1, 2):
            run(data, "mamba_1b", b[1], b[2], s, "explain", ckpt=True)
            name = f"explain_{ds}_mamba_1b_{cfg(b[1], b[2])}_s{s}"
            p = f"{RX}/e4_{ds}_s{s}.json"
            if os.path.exists(p) and ok(p):
                continue
            model = X.build("mamba_1b", data["nI"], drop=b[2]).to(S.DEV)
            model.load_state_dict(torch.load(f"{RX}/ckpt/{name}.pt", map_location=S.DEV))
            t0 = time.time()
            r = E4.explain(model, data, n_users=1000, seed=0)
            r.update(dataset=ds, seed=s, model="mamba_1b", test_ndcg10=json.load(open(f"{RX}/{name}.json"))["test"]["NDCG@10"])
            json.dump(r, open(p + ".tmp", "w")); os.replace(p + ".tmp", p)
            log(f"  e4 {ds} s{s}: spearman {r['spearman']} exact max {r['ha_rel_error_max']:.1e} {time.time() - t0:.0f}s")
            del model; release()


def _dayshuf(base, seeds):
    X.make_day_shuffle(base)
    data = X.load(f"{base}_ds")
    for s in seeds:                                               # seed-major, key mixers first (order only)
        for kind in ["mamba", "ema", "mean", "sasrec", "lti", "last"]:
            b = best("ml1m", kind, GRID0)                         # MovieLens-1M configurations
            k = "ema_w1" if kind == "ema" else kind
            run(data, k, b[1], b[2], s, "dayshuf", bs=128)


def step_dayshuf():
    """MovieLens with the order inside each calendar day randomised (rating sessions), six mixers, seeds 0-2."""
    _dayshuf("ml1m", (0, 1, 2))


def step_dayshuf20():
    _dayshuf("ml20m", (0, 1, 2))


def step_kuairec():
    """KuaiRec (short videos; long, dense histories in viewing order): six mixers, MovieLens-1M configurations,
    seeds 0-2; checkpoints of seed 0 for the mechanism analyses."""
    data = X.load("kuairec")
    for kind in ["last", "mean", "ema", "lti", "mamba", "sasrec"]:
        b = best("ml1m", kind, GRID0)
        k = "ema_w1" if kind == "ema" else kind
        for s in (0, 1, 2):
            run(data, k, b[1], b[2], s, "kuairec", bs=128, ckpt=(s == 0))


SYN_GRID = [(1e-3, 0.2), (3e-3, 0.2)]


def step_synth():
    """plan S2 E3: synthetic capability tasks; 7 mixers; grid lr {1e-3, 3e-3} x dropout 0.2 at seed 0 (selected by
    validation NDCG@10), then seeds 0-2; patience 15 validations, at most 300 epochs; no history masking."""
    for task in ("markov1", "markov2", "period"):
        data = X.synth_data(task)
        for kind in MAIN:
            for lr, dr in SYN_GRID:
                run(data, kind, lr, dr, 0, "syntune", patience=15, max_epochs=300)
            bb = None
            for lr, dr in SYN_GRID:
                p = f"{RX}/syntune_{data['name']}_{kind}_{cfg(lr, dr)}_s0.json"
                if os.path.exists(p) and ok(p):
                    v = json.load(open(p))["val"]["NDCG@10"]
                    if bb is None or v > bb[0]:
                        bb = (v, lr, dr)
            for s in (0, 1, 2):
                run(data, kind, bb[1], bb[2], s, "synth", patience=15, max_epochs=300)


def _tune_then_run(ds, ref, src_phase, dst_phase):
    """Protocol-grid tuning on `ds` (seed 0), then seeds 0-2 of the selected configuration under `dst_phase`.
    Where the selection equals the configuration of `ref` (used by the `src_phase` runs), those runs are copied."""
    import shutil
    data = X.load(ds)
    six = ["last", "mean", "ema", "lti", "mamba", "sasrec"]
    for kind in six:
        k = "ema_w1" if kind == "ema" else kind
        for lr, dr in GRID0:
            run(data, k, lr, dr, 0, "tune", bs=128)
    for kind in six:
        k = "ema_w1" if kind == "ema" else kind
        b = best(ds, k, GRID0)
        b1 = best(ref, kind, GRID0)
        log(f"  {ds} selection {k}: lr {b[1]:g} drop {b[2]:g} ({ref}: lr {b1[1]:g} drop {b1[2]:g})")
        for s in (0, 1, 2):
            if (b[1], b[2]) == (b1[1], b1[2]):
                src = f"{src_phase}_{ds}_{k}_{cfg(b[1], b[2])}_s{s}"
                dst = f"{dst_phase}_{ds}_{k}_{cfg(b[1], b[2])}_s{s}"
                if not os.path.exists(f"{RX}/{dst}.json") and os.path.exists(f"{RX}/{src}.json"):
                    r = json.load(open(f"{RX}/{src}.json")); r["phase"] = dst_phase
                    json.dump(r, open(f"{RX}/{dst}.json", "w"))
                    shutil.copy(f"{RX}/ranks/{src}.npz", f"{RX}/ranks/{dst}.npz")
                    continue
            run(data, k, b[1], b[2], s, dst_phase, bs=128)


def step_sasp02():
    """plan S2 sec. 11: SASRec with positional embeddings initialised N(0, 0.02) (RecBole) instead of the
    nn.Embedding default N(0, 1) of the frozen s1_lib. Main datasets: protocol grid at seed 0, then seeds 0-4.
    Added datasets: chosen as for the other mixers (KuaiRec: own tuning; ML-20M and the day-shuffled MovieLens
    splits: the ML-1M configuration; tie-randomised Amazon: the configuration of the original split)."""
    k = "sasrec_p02"
    for ds in DS4:
        data = X.load(ds)
        for lr, dr in GRID0:
            run(data, k, lr, dr, 0, "tune")
        b = best(ds, k, GRID0)
        for s in range(5):
            run(data, k, b[1], b[2], s, "final")
    data = X.load("kuairec")
    for lr, dr in GRID0:
        run(data, k, lr, dr, 0, "tune", bs=128)
    bk = best("kuairec", k, GRID0)
    for s in (0, 1, 2):
        run(data, k, bk[1], bk[2], s, "kuaituned", bs=128)
    b1 = best("ml1m", k, GRID0)
    for ds, ph in (("ml20m", "ml20m"), ("ml1m_ds", "dayshuf"), ("ml20m_ds", "dayshuf")):
        data = X.load(ds)
        for s in (0, 1, 2):
            run(data, k, b1[1], b1[2], s, ph, bs=128)
    for ds in AMZ:
        data = X.load(f"{ds}_tr")
        b = best(ds, k, GRID0)
        for s in (0, 1, 2):
            run(data, k, b[1], b[2], s, "ties")


def step_seeds5():
    """Seeds 3-4 for KuaiRec (configurations tuned on KuaiRec) and for the day-shuffled MovieLens-1M split (configurations
    of the original split, and those tuned on the randomised split), so that these comparisons have five seeds like the
    main datasets. Includes sasrec_p02."""
    six = ["last", "mean", "ema", "lti", "mamba", "sasrec", "sasrec_p02"]
    data = X.load("kuairec")
    for kind in six:
        k = "ema_w1" if kind == "ema" else kind
        b = best("kuairec", k, GRID0)
        if b is None:
            log(f"  seeds5: no KuaiRec tuning for {k} yet, skipped"); continue
        for s in (3, 4):
            run(data, k, b[1], b[2], s, "kuaituned", bs=128)
    data = X.load("ml1m_ds")
    for kind in six:
        k = "ema_w1" if kind == "ema" else kind
        b1 = best("ml1m", kind if kind != "sasrec_p02" else k, GRID0)
        if b1 is None:
            log(f"  seeds5: no ML-1M tuning for {k} yet, skipped"); continue
        for s in (3, 4):
            run(data, k, b1[1], b1[2], s, "dayshuf", bs=128)
        if kind != "sasrec_p02":
            bt = best("ml1m_ds", k, GRID0)
            for s in (3, 4):
                if (bt[1], bt[2]) == (b1[1], b1[2]):           # same configuration: copy the dayshuf run
                    src = f"dayshuf_ml1m_ds_{k}_{cfg(bt[1], bt[2])}_s{s}"
                    dst = f"dstuned_ml1m_ds_{k}_{cfg(bt[1], bt[2])}_s{s}"
                    if not os.path.exists(f"{RX}/{dst}.json") and os.path.exists(f"{RX}/{src}.json"):
                        import shutil
                        r = json.load(open(f"{RX}/{src}.json")); r["phase"] = "dstuned"
                        json.dump(r, open(f"{RX}/{dst}.json", "w"))
                        shutil.copy(f"{RX}/ranks/{src}.npz", f"{RX}/ranks/{dst}.npz")
                    continue
                run(data, k, bt[1], bt[2], s, "dstuned", bs=128)


def step_nopos():
    """Why is SASRec the most accurate mixer on KuaiRec? SASRec without positional information (KuaiRec, the
    configuration tuned for sasrec_p02, seeds 0-4)."""
    data = X.load("kuairec")
    b = best("kuairec", "sasrec_p02", GRID0)
    for s in range(5):
        run(data, "sasrec_nopos", b[1], b[2], s, "kuaituned", bs=128)


def step_lastfm():
    """Last.fm-1K, first listens (prep_lastfm1k.py): long histories in listening order, 20 test points per user.
    Training on all interactions (chunked windows; 990 users would give only 990 windows of the most recent L + 1),
    batch 128; protocol grid at seed 0, then seeds 0-2 (phase lastfm). SASRec with positional init N(0, 0.02)."""
    data = X.load("lastfm")
    kinds = ["mamba", "ema_w1", "mean", "sasrec_p02", "lti", "last"]
    for k in kinds:
        for lr, dr in GRID0:
            run(data, k, lr, dr, 0, "tune", bs=128, chunked=True)
    for s in (0, 1, 2):
        for k in kinds:
            b = best("lastfm", k, GRID0)
            run(data, k, b[1], b[2], s, "lastfm", bs=128, chunked=True)


def step_big():
    """Robustness (IPM revision): larger models, d = 128 and four blocks; MovieLens-1M and KuaiRec, configurations of
    the d = 64 tuning, seeds 0-2, batch 128."""
    for ds, ref in (("ml1m", "ml1m"), ("kuairec", "kuairec")):
        data = X.load(ds)
        for s in (0, 1, 2):
            for kind in ["mamba", "ema", "mean", "lti", "sasrec_p02"]:
                k = "ema_w1" if kind == "ema" else kind
                b = best(ref, k if ds == "kuairec" else kind, GRID0)
                run(data, k, b[1], b[2], s, "big", d=128, blocks=4, bs=128)


def step_bigtune():
    """Robustness (IPM revision): the d = 128, four-block models with their own learning rate, selected on validation
    with seed 0 from 3e-4, 1e-3, 3e-3 at the dropout of the d = 64 configuration; then seeds 1-2 of the selected rate.
    Added because the d = 64 learning rate of Mamba (3e-3) fails at this size on MovieLens-1M (phase big).
    Where the selected rate is the d = 64 one, the big runs are the result and nothing is rerun."""
    for ds, ref in (("ml1m", "ml1m"), ("kuairec", "kuairec")):
        data = X.load(ds)
        for kind in ["mamba", "ema", "mean", "lti", "sasrec_p02"]:
            k = "ema_w1" if kind == "ema" else kind
            b = best(ref, k if ds == "kuairec" else kind, GRID0)
            dr, vals = b[2], {}
            for lr in (3e-4, 1e-3, 3e-3):
                src = f"{RX}/big_{ds}_{k}_{cfg(lr, dr)}_s0.json"
                if lr == b[1] and os.path.exists(src) and ok(src):
                    vals[lr] = json.load(open(src))["val_ndcg10"]
                else:
                    r = run(data, k, lr, dr, 0, "bigtune", d=128, blocks=4, bs=128)
                    if r is not None:                                  # None: out of memory, logged by run()
                        vals[lr] = r["val_ndcg10"]
            lr = max(vals, key=vals.get)
            log(f"  bigtune {ds} {k}: " + ", ".join(f"lr {a:g} val {v:.4f}" for a, v in vals.items()) +
                f" -> lr {lr:g} (d = 64: {b[1]:g})")
            if lr != b[1]:
                for s in (1, 2):
                    run(data, k, lr, dr, s, "bigtune", d=128, blocks=4, bs=128)


def step_gsplit():
    """Robustness (IPM revision): global temporal split instead of leave-one-out (s1_ext.make_global_split: one
    cutoff at the 0.9 quantile of all timestamps, test target = first interaction after it). MovieLens-1M and
    Sports, configurations of the leave-one-out tuning, seeds 0-2 (seed-major, so partial results are usable)."""
    for ds in ("ml1m", "sports"):
        X.make_global_split(ds)
    for s in (0, 1, 2):
        for ds in ("ml1m", "sports"):
            data = X.load(f"{ds}_gt")
            for kind in ["mamba", "ema", "mean", "lti", "sasrec_p02", "last"]:
                b = best(ds, kind, GRID0)
                k = "ema_w1" if kind == "ema" else kind
                run(data, k, b[1], b[2], s, "gsplit", bs=128 if ds == "ml1m" else 256)


def step_lastfm5():
    """Last.fm-1K seeds 3-4 (same configurations as step_lastfm), so that Last.fm has five seeds like KuaiRec."""
    data = X.load("lastfm")
    for s in (3, 4):
        for k in ["mamba", "ema_w1", "mean", "sasrec_p02", "lti", "last"]:
            b = best("lastfm", k, GRID0)
            run(data, k, b[1], b[2], s, "lastfm", bs=128, chunked=True)


def step_kuaitune():
    """KuaiRec with its own tuning (phase kuaituned); the kuairec runs used the MovieLens-1M configurations."""
    _tune_then_run("kuairec", "ml1m", "kuairec", "kuaituned")


def step_dstune():
    """MovieLens-1M with day-shuffled order and its own tuning (phase dstuned); the dayshuf runs used the
    configurations of the original MovieLens-1M split, and most of them stopped at the first validations."""
    _tune_then_run("ml1m_ds", "ml1m", "dayshuf", "dstuned")


ABL = ["lti_n1", "lti_c1", "lti_n1c1"]


def step_abl():
    """IPM revision: which part of the time-invariant block matters? 2 x 2 factorial of the LTI mixer: state size per
    channel N in {1, 16} x causal convolution width in {1, 4} (N = 16 with width 4 is 'lti'; the gate, projections and
    D skip are kept in every variant). Synthetic tasks markov2 and period first (as in step_synth), then the four main
    datasets with protocol-grid tuning at seed 0 and seeds 0-2 of the selected configuration (phase abl)."""
    for task in ("markov2", "period"):
        data = X.synth_data(task)
        for k in ABL:
            for lr, dr in SYN_GRID:
                run(data, k, lr, dr, 0, "syntune", patience=15, max_epochs=300)
            bb = None
            for lr, dr in SYN_GRID:
                p = f"{RX}/syntune_{data['name']}_{k}_{cfg(lr, dr)}_s0.json"
                if os.path.exists(p) and ok(p):
                    v = json.load(open(p))["val"]["NDCG@10"]
                    if bb is None or v > bb[0]:
                        bb = (v, lr, dr)
            for s in (0, 1, 2):
                run(data, k, bb[1], bb[2], s, "synth", patience=15, max_epochs=300)
    for ds in DS4:
        data = X.load(ds)
        for k in ABL:
            for lr, dr in GRID0:
                run(data, k, lr, dr, 0, "tune")
        for k in ABL:
            b = best(ds, k, GRID0)
            log(f"  abl {ds} selection {k}: lr {b[1]:g} drop {b[2]:g}")
            for s in (0, 1, 2):
                run(data, k, b[1], b[2], s, "abl")


ASYM_GRID = [(lr, dr, wd) for lr in (1e-4, 3e-4, 1e-3, 3e-3) for dr in (0.1, 0.2, 0.3, 0.5) for wd in (0.0, 1e-4)]


def step_asym():
    """IPM revision, asymmetric tuning: Mamba and its LTI version get a 32-configuration grid (learning rate x dropout x
    weight decay) on Sports and MovieLens-1M, while the recency filter keeps the 2 x 2 protocol grid. Selection by
    validation NDCG@10 of seed 0 (configurations already run in the tune phase are reused), then seeds 0-2 (phase asym)."""
    for ds in ("sports", "ml1m"):
        data = X.load(ds)
        for kind in ("mamba", "lti"):
            vals = {}
            for lr, dr, wd in ASYM_GRID:
                v = tune_val(ds, kind, lr, dr) if wd == 0 else None
                if v is None:
                    r = run(data, kind, lr, dr, 0, "tuneasym", wd=wd)
                    v = r["val"]["NDCG@10"] if r else None
                if v is not None:
                    vals[(lr, dr, wd)] = v
            lr, dr, wd = max(vals, key=vals.get)
            log(f"  asym {ds} {kind}: {len(vals)} configurations, best lr {lr:g} drop {dr:g} wd {wd:g} "
                f"(val {vals[(lr, dr, wd)]:.4f}; protocol grid best {best(ds, kind, GRID0)[1:]})")
            for s in (0, 1, 2):
                run(data, kind, lr, dr, s, "asym", wd=wd)


def step_seeds10ml():
    """IPM revision: seeds 5-9 on MovieLens-1M for the mixers of H4 and H5 (last + mean, EMA, LTI, Mamba, SASRec),
    main configurations, so that MovieLens-1M has ten seeds like the Amazon datasets (phase seedx)."""
    data = X.load("ml1m")
    for s in range(5, 10):
        for kind in ("mamba", "mean", "lti", "sasrec", "ema"):
            b = best("ml1m", kind, GRID0)
            run(data, kind, b[1], b[2], s, "seedx")


def step_biglr():
    """IPM revision: the d = 128, four-block models whose learning rate was selected at (or tied at) the lower edge of
    {3e-4, 1e-3, 3e-3} get lr 1e-4 at seed 0 (ML-1M Mamba and LTI, KuaiRec SASRec with RecBole initialisation); where
    1e-4 is better on validation, seeds 1-2 are run with it too (phase bigtune)."""
    for ds, kind in (("ml1m", "mamba"), ("ml1m", "lti"), ("kuairec", "sasrec_p02")):
        data = X.load(ds)
        dr = best(ds, kind, GRID0)[2]
        vals = {}
        for lr in (3e-4, 1e-3, 3e-3):
            for ph in ("big", "bigtune"):
                p = f"{RX}/{ph}_{ds}_{kind}_{cfg(lr, dr)}_s0.json"
                if os.path.exists(p) and ok(p):
                    vals[lr] = json.load(open(p))["val_ndcg10"]
        r = run(data, kind, 1e-4, dr, 0, "bigtune", d=128, blocks=4, bs=128)
        if r is None:
            continue
        old = max(vals, key=vals.get)
        log(f"  biglr {ds} {kind}: lr 1e-4 val {r['val_ndcg10']:.4f}; previous best lr {old:g} val {vals[old]:.4f}")
        if r["val_ndcg10"] > vals[old]:
            for s in (1, 2):
                run(data, kind, 1e-4, dr, s, "bigtune", d=128, blocks=4, bs=128)


STEPS = {"ckpt": step_ckpt, "ties": step_ties, "m4r": step_m4r, "ml20m": step_ml20m, "tune": step_tune,
         "finalx": step_finalx, "emainit": step_emainit, "ctx": step_ctx, "tune128": step_tune128,
         "gruln": step_gruln, "patience": step_patience, "dtinit": step_dtinit, "mamba2": step_mamba2,
         "explain": step_explain, "synth": step_synth, "dayshuf": step_dayshuf, "dayshuf20": step_dayshuf20, "kuairec": step_kuairec,
         "kuaitune": step_kuaitune, "dstune": step_dstune, "sasp02": step_sasp02, "seeds5": step_seeds5, "nopos": step_nopos, "lastfm": step_lastfm, "big": step_big, "bigtune": step_bigtune, "gsplit": step_gsplit, "lastfm5": step_lastfm5, "abl": step_abl, "asym": step_asym,
         "seeds10ml": step_seeds10ml, "biglr": step_biglr}

if __name__ == "__main__":
    gb = float(os.environ.get("S1_RESERVE_GB", "0"))
    if gb > 0 and S.DEV.type == "cuda":                       # allocate once, keep in the caching allocator
        _pool = torch.empty(int(gb * 2 ** 30), dtype=torch.uint8, device=S.DEV); del _pool
    todo = sys.argv[1:] or list(STEPS)
    log(f"runext start: {todo} duty={os.environ.get('S1_DUTY', '0')}")
    for st in todo:
        log(f"step {st} start")
        STEPS[st]()
        log(f"step {st} done")
        release()
    log("#runext done")
