"""Tie-only randomisation on MovieLens.

Within a user, interactions that share the exact same timestamp are put in random order (fixed seed) before the
leave-one-out split; the order across different timestamps is kept. This separates the order of same-second ratings
(file order: random on ML-1M, ascending movie id on ML-20M) from the order across seconds. Mixers, MovieLens-1M
configurations, batch size and seeds are the same as the within-day randomisation (s1_runext._dayshuf); results go
to results/runs_ext with phase 'tieonly', so the existing analysis code reads them unchanged.

Usage (from the repository root):  python -u src/run_tieonly.py [ml1m] [ml20m]
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # src/
import s1_runext as R

S, X = R.S, R.X
for _ds in ("ml1m", "ml20m"):
    S.PATHS[f"{_ds}_tr"] = f"{X.EXT_DATA}/{_ds}_tr"
    S.MAXLEN[f"{_ds}_tr"] = 200

KINDS = {"ml1m": ["mamba", "ema", "mean", "sasrec", "lti", "last", "sasrec_p02"],
         "ml20m": ["mamba", "ema", "mean", "sasrec", "lti", "last"]}


def tieonly(base, seeds=(0, 1, 2)):
    X.make_tie_random(base)
    data = X.load(f"{base}_tr")
    for s in seeds:                                   # seed-major, key mixers first (order only)
        for kind in KINDS[base]:
            b = R.best("ml1m", "sasrec" if kind == "sasrec_p02" else kind, R.GRID0)
            if kind == "sasrec_p02":                  # the RecBole-initialised SASRec keeps its own configuration
                b = (None, 1e-3, 0.2)
            k = "ema_w1" if kind == "ema" else kind
            R.run(data, k, b[1], b[2], s, "tieonly", bs=128)


if __name__ == "__main__":
    todo = sys.argv[1:] or ["ml1m", "ml20m"]
    R.log(f"tieonly start: {todo} dev={S.DEV}")
    for base in todo:
        R.log(f"tieonly {base} start")
        tieonly(base)
        R.log(f"tieonly {base} done")
    R.log("#tieonly done")
