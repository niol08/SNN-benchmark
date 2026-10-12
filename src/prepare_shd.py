"""
Download the Spiking Heidelberg Digits (SHD) dataset and bin the raw spike
events into a fixed-size tensor the whole pipeline can consume.

SHD is natively event-based: each sample is a list of (spike_time, channel)
pairs over 700 input channels (cochlea model), labelled as one of 20 spoken
digits (0-9 in English + German). We turn each sample into a binary tensor

    X[sample, t, c]  in {0, 1}      shape (N, T, C)

by (a) dropping spikes past MAX_TIME, (b) binning time into T bins, and
(c) grouping the 700 channels into C = 700 / GROUP coarser channels. The
coarser channel count keeps the downstream model small enough to run on a
microcontroller / SBC later, while staying a real spiking dataset.

Output: data/shd_prepared.npz  with X_train,y_train,X_test,y_test (uint8/int64)
and the binning metadata. Idempotent: re-running skips completed steps.

Run under the MAIN venv (needs h5py, requests):  venv/bin/python src/prepare_shd.py
"""
import gzip
import os
import shutil
import sys

import h5py
import numpy as np
import requests

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
BASE_URL = "https://zenkelab.org/datasets"
FILES = {
    "train": "shd_train.h5.gz",
    "test": "shd_test.h5.gz",
}

# --- binning configuration (single source of truth for the prepared tensor) ---
MAX_TIME = 1.0     # seconds; spikes at/after this are dropped
T = 100            # number of time bins  -> dt_bin = MAX_TIME / T = 10 ms
N_CHANNELS_RAW = 700
GROUP = 10         # merge this many adjacent channels -> C = 70
C = N_CHANNELS_RAW // GROUP


def _download(name: str) -> str:
    """Download a .h5.gz if absent; return local gz path."""
    gz_path = os.path.join(DATA_DIR, FILES[name])
    if os.path.exists(gz_path) and os.path.getsize(gz_path) > 0:
        print(f"[skip] {FILES[name]} already downloaded")
        return gz_path
    url = f"{BASE_URL}/{FILES[name]}"
    print(f"[get ] {url}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(gz_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    pct = 100 * done / total
                    print(f"\r       {done>>20:4d}/{total>>20} MB ({pct:4.1f}%)",
                          end="", flush=True)
        print()
    return gz_path


def _gunzip(gz_path: str) -> str:
    """Decompress .h5.gz -> .h5 if absent; return local h5 path."""
    h5_path = gz_path[:-3]  # strip ".gz"
    if os.path.exists(h5_path) and os.path.getsize(h5_path) > 0:
        print(f"[skip] {os.path.basename(h5_path)} already decompressed")
        return h5_path
    print(f"[gz  ] {os.path.basename(gz_path)} -> {os.path.basename(h5_path)}")
    with gzip.open(gz_path, "rb") as f_in, open(h5_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    return h5_path


def _bin_file(h5_path: str):
    """Bin one SHD .h5 into (X uint8 [N,T,C], y int64 [N])."""
    dt_bin = MAX_TIME / T
    with h5py.File(h5_path, "r") as f:
        times = f["spikes"]["times"]
        units = f["spikes"]["units"]
        labels = np.asarray(f["labels"], dtype=np.int64)
        n = len(labels)
        X = np.zeros((n, T, C), dtype=np.uint8)
        dropped = 0
        total = 0
        for i in range(n):
            ts = np.asarray(times[i])
            us = np.asarray(units[i])
            total += ts.size
            keep = ts < MAX_TIME
            dropped += int((~keep).sum())
            ts, us = ts[keep], us[keep]
            tb = np.minimum((ts / dt_bin).astype(np.int64), T - 1)
            cb = np.minimum(us // GROUP, C - 1)
            X[i, tb, cb] = 1  # binarize: a spike (or several) in the bin -> 1
    frac = 100 * dropped / max(total, 1)
    print(f"       {os.path.basename(h5_path)}: N={n}  spikes dropped past "
          f"{MAX_TIME}s: {dropped}/{total} ({frac:.2f}%)")
    return X, labels


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    out = os.path.join(DATA_DIR, "shd_prepared.npz")
    if os.path.exists(out):
        print(f"[skip] {out} already exists; delete it to rebuild")
        d = np.load(out)
        print(f"       X_train={d['X_train'].shape}  X_test={d['X_test'].shape}  "
              f"classes={np.unique(d['y_train']).size}")
        return

    prepared = {}
    for split in ("train", "test"):
        gz = _download(split)
        h5 = _gunzip(gz)
        X, y = _bin_file(h5)
        prepared[f"X_{split}"] = X
        prepared[f"y_{split}"] = y

    np.savez_compressed(
        out,
        T=T, C=C, group=GROUP, max_time=MAX_TIME, dt_bin=MAX_TIME / T,
        **prepared,
    )
    xtr = prepared["X_train"]
    print(f"[done] wrote {out}")
    print(f"       X_train={xtr.shape} dtype={xtr.dtype}  "
          f"mean active bins/sample={xtr.reshape(len(xtr), -1).sum(1).mean():.1f}")
    print(f"       classes={np.unique(prepared['y_train']).size}  "
          f"train N={len(prepared['y_train'])}  test N={len(prepared['y_test'])}")


if __name__ == "__main__":
    sys.exit(main())
