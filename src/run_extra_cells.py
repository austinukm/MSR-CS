"""Protocol table, missing cells: within-day randomisation on KuaiRec and Last.fm-1K, and on Electronics the placebos
(Mamba retrained on the original split with the runner that evaluates pi_-1 and last-only) plus tie randomisation.
Configurations are those of the main runs of each dataset (KuaiRec: own tuning; Last.fm: own tuning; Electronics:
those of Sports). Re-running resumes: finished runs are skipped, an interrupted run continues from its checkpoint.
Usage (from the repository root): python -u src/run_extra_cells.py [kuairec] [lastfm] [elec]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # src/
import numpy as np, pandas as pd
import s1_runext as R
S, X = R.S, R.X

for _ds in ("kuairec", "lastfm"):
    S.PATHS[f"{_ds}_ds"] = f"{X.EXT_DATA}/{_ds}_ds"
    S.MAXLEN[f"{_ds}_ds"] = S.MAXLEN.get(_ds, 50)
S.PATHS["elec_tr"] = f"{X.EXT_DATA}/elec_tr"
S.MAXLEN["elec_tr"] = S.MAXLEN.get("elec", 50)

# configurations of the main runs (learning rate, dropout), read off the run files of seed 0
KUAI = {"mamba": (1e-3, .5), "ema_w1": (3e-3, .5), "mean": (3e-3, .5), "sasrec": (1e-3, .2), "lti": (3e-3, .5),
        "last": (1e-3, .5), "sasrec_p02": (1e-3, .2)}
LFM = {"mamba": (3e-3, .2), "ema_w1": (3e-3, .2), "lti": (1e-3, .2), "last": (1e-3, .2), "mean": (3e-3, .2),
       "sasrec_p02": (1e-3, .2)}
ELEC = {"mamba": (1e-3, .5), "ema": (1e-3, .2)}


def make_day_shuffle_multi(ds, k_test=20):
    """Within-day randomisation for a split with k_test test points per user (Last.fm-1K): all first listens of a user
    are put in random order within each calendar day (UTC; fixed seed), order across days kept, then split again
    as in prep_lastfm1k.py: the last k_test are test points, the one before is the validation target, the rest is
    training. Timestamps are set to the start of the day so that the loader keeps the random order."""
    src, dst = S.PATHS[ds], S.PATHS[f"{ds}_ds"]
    if os.path.exists(f"{dst}/tests.csv"):
        return dst
    r = pd.concat([pd.read_csv(f"{src}/{s}.csv") for s in ("train", "val", "test")], ignore_index=True)
    r = r[["user_id", "item_id", "rating", "timestamp"]]
    r["day"] = r.timestamp // 86400
    r["k"] = np.random.default_rng(X.TIE_SEED).random(len(r))
    r = r.sort_values(["user_id", "day", "k"]).reset_index(drop=True)
    r["timestamp"] = (r.day * 86400).astype(np.int64)
    r["rk"] = r.groupby("user_id").cumcount(ascending=False)
    tr = r[r.rk > k_test].reset_index(drop=True)
    assert (np.lexsort((np.arange(len(tr)), tr.timestamp.values, tr.user_id.values)) == np.arange(len(tr))).all()
    os.makedirs(dst, exist_ok=True)
    cols = ["user_id", "item_id", "rating", "timestamp"]
    te = r[r.rk < k_test].copy()
    te["k"] = k_test - 1 - te.rk
    parts = {"train": r[r.rk > k_test][cols], "val": r[r.rk == k_test][cols], "test": te[cols],
             "tests": te.sort_values(["user_id", "k"])[cols + ["k"]]}
    for name, df in parts.items():
        df.to_csv(f"{dst}/{name}.csv.tmp", index=False, lineterminator="\n")
        os.replace(f"{dst}/{name}.csv.tmp", f"{dst}/{name}.csv")
    return dst


def kuairec():
    X.make_day_shuffle("kuairec")
    data = X.load("kuairec_ds")
    for s in (0, 1, 2):
        for kind in ["mamba", "ema_w1", "sasrec", "lti", "mean", "last", "sasrec_p02"]:
            R.run(data, kind, *KUAI[kind], s, "dayshuf", bs=128)


def lastfm():
    make_day_shuffle_multi("lastfm")
    data = X.load("lastfm_ds")
    for s in (0, 1, 2):
        for kind in ["mamba", "ema_w1", "last", "lti", "mean", "sasrec_p02"]:
            R.run(data, kind, *LFM[kind], s, "dayshuf", bs=128)


def elec():
    data = X.load("elec")
    for s in (0, 1, 2):                                   # placebos on the original split (pi_-1, last only)
        R.run(data, "mamba", *ELEC["mamba"], s, "ckpt", bs=128, ckpt=(s == 0))
    X.make_tie_random("elec")
    data = X.load("elec_tr")
    for s in (0, 1, 2):
        for kind in ["mamba", "ema"]:
            R.run(data, kind, *ELEC[kind], s, "ties", bs=128)


if __name__ == "__main__":
    todo = sys.argv[1:] or ["kuairec", "lastfm", "elec"]
    R.log(f"extra cells start: {todo} dev={S.DEV}")
    for step in todo:
        R.log(f"extra cells {step} start"); globals()[step](); R.log(f"extra cells {step} done")
    R.log("#extra cells done")
