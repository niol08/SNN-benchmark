"""
Build a GRADED (non-binarised) SHD input tensor for the accuracy ablation
(reviewer item 7). Identical binning to prepare_shd.py -- same T=100 bins, same
700->70 channel grouping, same 1 s window -- except the per-bin value is the
EVENT COUNT rather than 1. This isolates exactly one factor: what the {0,1}
binarisation of prepare_shd.py discards.

    X[sample, t, c] = number of raw spikes in (bin t, grouped-channel c)   (float32)

We keep it in a separate file (data/shd_graded.npz) so the canonical binary
prepared tensor is untouched. The ablation harness (ablate_accuracy.py) loads this
and applies the same train/val split and normalisation.

Run under the MAIN venv (needs h5py):  venv/bin/python src/prepare_shd_graded.py
"""
import os
import sys

import h5py
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MAX_TIME = 1.0
T = 100
N_CHANNELS_RAW = 700
GROUP = 10
C = N_CHANNELS_RAW // GROUP


def _bin_file_graded(h5_path):
    """Bin one SHD .h5 into (X uint16 [N,T,C] event counts, y int64 [N])."""
    dt_bin = MAX_TIME / T
    with h5py.File(h5_path, "r") as f:
        times = f["spikes"]["times"]
        units = f["spikes"]["units"]
        labels = np.asarray(f["labels"], dtype=np.int64)
        n = len(labels)
        X = np.zeros((n, T, C), dtype=np.uint16)
        for i in range(n):
            ts = np.asarray(times[i])
            us = np.asarray(units[i])
            keep = ts < MAX_TIME
            ts, us = ts[keep], us[keep]
            tb = np.minimum((ts / dt_bin).astype(np.int64), T - 1)
            cb = np.minimum(us // GROUP, C - 1)
            # accumulate counts (binary version would assign 1)
            np.add.at(X[i], (tb, cb), 1)
    return X, labels


def main():
    out = os.path.join(DATA_DIR, "shd_graded.npz")
    if os.path.exists(out):
        print(f"[skip] {out} already exists; delete it to rebuild")
        d = np.load(out)
        print(f"       X_train={d['X_train'].shape}  X_test={d['X_test'].shape}  "
              f"max count={int(d['X_train'].max())}")
        return
    prepared = {}
    for split in ("train", "test"):
        h5 = os.path.join(DATA_DIR, f"shd_{split}.h5")
        if not os.path.exists(h5):
            print(f"[err ] {h5} not found; run prepare_shd.py first (it decompresses "
                  f"the .h5.gz).")
            return 1
        X, y = _bin_file_graded(h5)
        prepared[f"X_{split}"] = X
        prepared[f"y_{split}"] = y
        occ = (X > 0).mean() * 100
        print(f"       {split}: X={X.shape} dtype={X.dtype}  max={int(X.max())}  "
              f"mean count/bin={X.mean():.3f}  occupied bins={occ:.2f}%")

    np.savez_compressed(out, T=T, C=C, group=GROUP, max_time=MAX_TIME,
                        dt_bin=MAX_TIME / T, **prepared)
    print(f"[done] wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
