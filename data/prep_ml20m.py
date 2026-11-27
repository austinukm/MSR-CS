"""MovieLens-20M -> the leave-one-out csv layout of the other datasets (second long-history dataset, added
2026-10-21 after the protocol). A fixed random 20% of the users (seed 20261021) is kept to bound the training cost;
then items and users with fewer than 5 interactions are removed iteratively (5-core). Every rating is an implicit
interaction; per user, interactions are sorted by time (ties: file order); last -> test, second last -> val.
Run with python -I (reads a downloaded file).
Usage: python -I data/prep_ml20m.py ml-20m.zip data/splits/ml20m
Input: ml-20m.zip from https://files.grouplens.org/datasets/movielens/ml-20m.zip (MD5 cd245b17a1ae2cc31bb14903e1204af3)."""
import sys, os, io, zipfile
import numpy as np, pandas as pd

src, dst = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(src) as z:
    r = pd.read_csv(io.BytesIO(z.read("ml-20m/ratings.csv")))
r.columns = ["user_id", "item_id", "rating", "timestamp"]
r["order"] = np.arange(len(r))
users = np.sort(r.user_id.unique())
keep = np.random.default_rng(20261021).choice(users, size=int(round(0.2 * len(users))), replace=False)
r = r[r.user_id.isin(keep)]
while True:                                                       # 5-core on the sample
    n0 = len(r)
    ic = r.item_id.value_counts(); r = r[r.item_id.isin(ic[ic >= 5].index)]
    uc = r.user_id.value_counts(); r = r[r.user_id.isin(uc[uc >= 5].index)]
    if len(r) == n0:
        break
r = r.sort_values(["user_id", "timestamp", "order"])
r["rk"] = r.groupby("user_id").cumcount(ascending=False)
os.makedirs(dst, exist_ok=True)
cols = ["user_id", "item_id", "rating", "timestamp"]
r[r.rk == 0][cols].to_csv(f"{dst}/test.csv", index=False, lineterminator="\n")
r[r.rk == 1][cols].to_csv(f"{dst}/val.csv", index=False, lineterminator="\n")
r[r.rk >= 2][cols].to_csv(f"{dst}/train.csv", index=False, lineterminator="\n")
n = r.groupby("user_id").size()
print(f"users {r.user_id.nunique()} items {r.item_id.nunique()} interactions {len(r)} "
      f"| per-user length mean {n.mean():.1f} median {n.median():.0f} min {n.min()}")
