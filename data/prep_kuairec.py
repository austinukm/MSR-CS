"""KuaiRec (Gao et al., CIKM 2022; short videos, Kuaishou) -> the leave-one-out csv layout of the other datasets.
Long-history, non-movie dataset added after the protocol. Uses the 'big matrix' (natural exposures of 7,176 users to
10,728 videos). A view is a positive interaction when watch_ratio > 2.0 (the example threshold of the dataset README).
Per user, positives are sorted by timestamp (ties: file order); then 5-core filtering; last -> test, second last -> val.
Run with python -I (reads a downloaded file).
Usage: python -I data/prep_kuairec.py KuaiRec.zip data/splits/kuairec
Input: KuaiRec.zip from https://zenodo.org/records/18164998 (MD5 261550d472c48eff4990fb13c0e5bcf7)."""
import sys, os, io, zipfile
import numpy as np, pandas as pd

src, dst = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(src) as z:
    name = [n for n in z.namelist() if n.endswith("big_matrix.csv")][0]
    r = pd.read_csv(io.BytesIO(z.read(name)), usecols=["user_id", "video_id", "timestamp", "watch_ratio"])
n_all = len(r)
r = r.dropna(subset=["timestamp"])
r = r[r.watch_ratio > 2.0].rename(columns={"video_id": "item_id"})
r["order"] = np.arange(len(r))
r = r.drop_duplicates(["user_id", "item_id"], keep="first")
while True:                                                       # 5-core
    n0 = len(r)
    ic = r.item_id.value_counts(); r = r[r.item_id.isin(ic[ic >= 5].index)]
    uc = r.user_id.value_counts(); r = r[r.user_id.isin(uc[uc >= 5].index)]
    if len(r) == n0:
        break
r = r.sort_values(["user_id", "timestamp", "order"])
r["rating"] = 1.0
r["timestamp"] = r.timestamp.round(3)
r["rk"] = r.groupby("user_id").cumcount(ascending=False)
os.makedirs(dst, exist_ok=True)
cols = ["user_id", "item_id", "rating", "timestamp"]
r[r.rk == 0][cols].to_csv(f"{dst}/test.csv", index=False, lineterminator="\n")
r[r.rk == 1][cols].to_csv(f"{dst}/val.csv", index=False, lineterminator="\n")
r[r.rk >= 2][cols].to_csv(f"{dst}/train.csv", index=False, lineterminator="\n")
n = r.groupby("user_id").size()
day = (r.timestamp // 86400)
print(f"big matrix rows {n_all}; positives (watch_ratio > 2) after 5-core: users {r.user_id.nunique()} items {r.item_id.nunique()} "
      f"interactions {len(r)} | per-user length mean {n.mean():.1f} median {n.median():.0f} min {n.min()} | "
      f"days per user median {r.assign(d=day).groupby('user_id').d.nunique().median():.0f}")
