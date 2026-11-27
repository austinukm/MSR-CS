# What Drives Selective State Space Models on Discrete Event Sequences?

Code for the paper

> Haojun Sun, Wandeep Kaur, and Shahrul Azman Mohd Noah.
> *What Drives Selective State Space Models on Discrete Event Sequences? A Controlled Study of Selectivity,
> Recency, and Benchmark Order.* Manuscript under review.

The study places seven sequence mixers (last item, causal mean, recency filter, time-invariant Mamba block,
selective Mamba block, SASRec, GRU4Rec) inside one identical wrapper and asks what input-dependent selectivity
adds on interaction logs, synthetic tasks, and non-recommendation event logs, and how much of the apparent
advantage of state space models depends on what benchmark timestamps record.

## Contents

| Folder | What it holds |
|---|---|
| `protocol/` | The analysis protocol written on 2026-10-17, before the confirmatory runs: Chinese original and English translation (the translation is reproduced in Section S5 of Online Resource 1) |
| `src/` | Models, training, evaluation, placebos, and the randomized-split experiments |
| `data/` | Split preparation scripts, SHA-256 hashes of every split, and the Amazon splits |

### `src/`

| File | Purpose |
|---|---|
| `s1_lib.py` | Shared wrapper, the seven mixers, training with full-softmax cross-entropy, full-catalog evaluation |
| `s1_run.py`, `s1_runall.py` | Tuning and final runs of the confirmatory study |
| `s1_ext.py`, `s1_runext.py` | Runs added after the protocol: within-day and tie randomized splits, test-time placebos with per-user ranks, Mamba4Rec and Mamba-2 references, wider grids, larger models, ML-20M, KuaiRec, Last.fm-1K, synthetic tasks, temporal split, factorial ablation |
| `run_tieonly.py` | Tie-only randomization on MovieLens-1M and MovieLens-20M |
| `run_extra_cells.py` | Within-day randomization on KuaiRec and Last.fm-1K; placebos and tie randomization on Electronics |
| `s1_mech.py` | Mechanism analyses on saved checkpoints: recency-filter half-lives, step-size variation, frozen selectivity |
| `cpu_deploy.py`, `latency_ext.py` | Convolution form of the time-invariant mixers and inference timing |

## Setup

```bash
pip install -r requirements.txt        # Python 3.13; mamba-ssm is needed for GPU training of the Mamba mixers
```

Splits are read from `data/splits/<dataset>/{train,val,test}.csv` (or the folder given by `S1_DATA`).

```bash
unzip data/amazon_splits.zip -d data/                                   # Baby, Sports, Clothing, Electronics
python -I data/prep_ml1m.py ml-1m.zip data/splits/ml1m                  # MovieLens-1M (GroupLens)
python -I data/prep_ml20m.py ml-20m.zip data/splits/ml20m               # MovieLens-20M (GroupLens)
python -I data/prep_kuairec.py KuaiRec.zip data/splits/kuairec          # KuaiRec (Zenodo)
python -I data/prep_lastfm1k.py lastfm-dataset-1K.tar.gz data/splits/lastfm   # Last.fm-1K (Zenodo)
python data/verify_splits.py                                            # statistics + hashes, compare with data/SHA256SUMS.txt
```

MovieLens, KuaiRec, and Last.fm-1K are not redistributed; `data/SHA256SUMS.txt` lists the hashes of the
official archives and of every split derived from them. Randomized splits are created from these by
`src/s1_ext.py` with a fixed seed.

## Running

```bash
python src/s1_run.py tune  ml1m mamba lti ema       # seed 0, grid over learning rate x dropout
python src/s1_run.py final ml1m mamba lti ema       # seeds 0-4 with the selected configuration
python src/s1_runext.py ties dayshuf ml20m          # added runs, by step name (see the STEPS table)
python -u src/run_tieonly.py ml1m ml20m
```

Each run writes one JSON file (configuration, validation and test metrics, timing) to `results/runs/` or
`results/runs_ext/`; runs that already exist are skipped. `DEV=cpu` forces the CPU.

## Still to be added

The per-run evaluation logs of all 2,455 training runs (with per-user test ranks), the statistical analysis
scripts that produce every table and figure, and the code and preprocessing of the supplementary checks
(Amazon 2023 Baby, BPI Challenge 2012, StackOverflow) will be added to this repository upon acceptance.

## License

MIT (see `LICENSE`). The datasets keep their own licenses.
