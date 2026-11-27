"""Last.fm-1K (Celma, 2010; listening events of 992 users) -> the split layout of the other datasets, first listens only.
Added after the protocol as a second long-history dataset whose order records consumption (plays, second resolution).
  song = (artist name, track name); consecutive duplicate plays removed; songs with >= 100 plays kept (as in the
  pilot of plan S2, sec. 12); then the FIRST listen of every (user, song) pair, in time order; then songs with >= 5
  listeners and users with >= 50 first listens (iterated).
Split per user: the last 20 first listens are test points (each predicted from everything before it), the one before
them is the validation target, the rest is training. Files: train.csv, val.csv, test.csv (all 20 test points, so that
the standard loader indexes every item) and tests.csv (the same rows with column k = 0..19).
The archive is read as data only (streamed; no member is extracted or executed), with integer codes per line so that
memory stays below 1 GB. Run with python -I.
Usage: python -I data/prep_lastfm1k.py lastfm-dataset-1K.tar.gz data/splits/lastfm"""
import sys, os, io, tarfile
from array import array
import numpy as np, pandas as pd

src, dst = sys.argv[1], sys.argv[2]
K_TEST, MIN_PLAYS, MIN_LISTENERS, MIN_USER = 20, 100, 5, 50
songs, us, ts_chunks, ss, buf = {}, array("i"), [], array("i"), []
n_raw = n_bad = 0
with tarfile.open(src, "r:gz") as tf:
    m = [x for x in tf.getmembers() if x.isfile() and x.name.endswith("userid-timestamp-artid-artname-traid-traname.tsv")][0]
    for line in io.TextIOWrapper(tf.extractfile(m), encoding="utf-8", errors="replace", newline="\n"):
        n_raw += 1
        f = line.rstrip("\n").split("\t")
        if len(f) != 6 or not (f[0] and f[1] and f[3] and f[5]):
            n_bad += 1; continue
        us.append(int(f[0][5:]))                                      # user_000639 -> 639
        buf.append(f[1].rstrip("Z"))
        ss.append(songs.setdefault(f[3] + "\x1f" + f[5], len(songs)))
        if len(buf) == 1_000_000:
            ts_chunks.append(np.array(buf, dtype="datetime64[s]").astype(np.int64)); buf = []
ts_chunks.append(np.array(buf, dtype="datetime64[s]").astype(np.int64))
df = pd.DataFrame({"u": np.frombuffer(us, np.int32), "t": np.concatenate(ts_chunks), "song": np.frombuffer(ss, np.int32)})
del us, ss, ts_chunks, buf
df = df.iloc[::-1].reset_index(drop=True)                             # the file lists each user newest first
df["o"] = np.arange(len(df))
df = df.sort_values(["u", "t", "o"], kind="stable").reset_index(drop=True)
keep = (df["song"].values != np.r_[-1, df["song"].values[:-1]]) | (df["u"].values != np.r_[-1, df["u"].values[:-1]])
df = df[keep]                                                         # consecutive duplicate plays removed
plays = df["song"].value_counts()
df = df[df["song"].isin(plays[plays >= MIN_PLAYS].index)]
n_plays = len(df)
df = df.drop_duplicates(["u", "song"], keep="first")                  # first listens
while True:
    n0 = len(df)
    ic = df["song"].value_counts(); df = df[df["song"].isin(ic[ic >= MIN_LISTENERS].index)]
    uc = df["u"].value_counts(); df = df[df["u"].isin(uc[uc >= MIN_USER].index)]
    if len(df) == n0:
        break
df = df.sort_values(["u", "t", "o"], kind="stable").reset_index(drop=True)
df["user_id"] = pd.factorize(df["u"], sort=True)[0] + 1
df["item_id"] = pd.factorize(df["song"], sort=True)[0] + 1
df["rating"] = 1.0
df["rk"] = df.groupby("user_id").cumcount(ascending=False)            # 0 = last first listen
os.makedirs(dst, exist_ok=True)
cols = ["user_id", "item_id", "rating", "t"]
out = lambda d, name: d[cols].rename(columns={"t": "timestamp"}).to_csv(f"{dst}/{name}", index=False, lineterminator="\n")
out(df[df.rk >= K_TEST + 1], "train.csv")
out(df[df.rk == K_TEST], "val.csv")
tests = df[df.rk < K_TEST].copy()
tests["k"] = K_TEST - 1 - tests["rk"]                                 # 0 = earliest test point
out(tests, "test.csv")
tests[["user_id", "item_id", "rating", "t", "k"]].rename(columns={"t": "timestamp"}).to_csv(
    f"{dst}/tests.csv", index=False, lineterminator="\n")
n = df.groupby("user_id").size()
same_t = df.duplicated(["user_id", "t"]).mean()
print(f"raw lines {n_raw:,} (skipped {n_bad:,} incomplete); songs {len(songs):,}; plays of songs with >= {MIN_PLAYS} "
      f"plays (no consecutive repeats) {n_plays:,}; first listens kept {len(df):,} | users {df.user_id.nunique()} "
      f"items {df.item_id.nunique():,} | per-user length mean {n.mean():.1f} median {n.median():.0f} min {n.min()} | "
      f"interactions per item {len(df) / df.item_id.nunique():.1f} | test points {len(tests):,} | "
      f"equal timestamps within a user {same_t:.2%}")
