"""
Variance study: retrain the shared SNN and the CNN baseline across several random
seeds and report mean +/- std of the metrics that depend on training stochasticity
(test accuracy, and for the SNN the spike/synop counts and energy proxy).

Why this exists: the headline tables report ONE frozen model (seed 0) because the
whole point of the paper is to replay that single model across substrates. A
reviewer still needs to know the seed-0 numbers are representative, not a lucky
draw. This script provides that mean/std WITHOUT disturbing the canonical
artifacts: it never writes results/weights.npz or the per-substrate rows. Only the
test set and the train/val split are held fixed (so runs are comparable and the
speaker-disjoint test set is identical); weight initialisation and batch order vary
with the seed, isolating optimisation variance.

Run under the MAIN venv:
    venv/bin/python src/variance_seeds.py --seeds 0 1 2 3 4 [--epochs 40]
Writes results/variance.npz (arrays indexed by seed) + prints a summary table.
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

from lif_spec import T, forward_reference, synops_from_spikes
from model import LIFNet
import train_snn as ts
import cnn_baseline as cb

HERE = os.path.dirname(__file__)
RESULTS = os.path.join(HERE, "..", "results")

E_MAC = 4.6e-12   # J per MAC   (Horowitz, ISSCC 2014, 45 nm) -- matches figs/paper
E_AC = 0.9e-12    # J per synaptic accumulate
# activity-independent per-step neuron ("leak") updates, one MAC-equiv each:
# (H+K)*T = (128+20)*100 = 14,800 (see src/energy.py). Added to the SNN proxy so
# the seed-variance energy matches summary.py's corrected figure.
SNN_LEAK_OPS = (128 + 20) * 100


def snn_data():
    """Fixed test set + fixed train/val split (random_state=0), as in train_snn."""
    Xtr_all, ytr_all, Xte, yte = ts.load_data(limit=None)
    Xtr, Xval, ytr, yval = train_test_split(
        Xtr_all, ytr_all, test_size=0.1, random_state=0, stratify=ytr_all)
    return Xtr, ytr, Xval, yval, Xte, yte


def cnn_data():
    import numpy as _np
    d = _np.load(cb.DATA)
    Xtr_all = _np.transpose(d["X_train"].astype(_np.float32), (0, 2, 1))  # (N,C,T)
    Xte = _np.transpose(d["X_test"].astype(_np.float32), (0, 2, 1))
    ytr_all, yte = d["y_train"], d["y_test"]
    Xtr, Xval, ytr, yval = train_test_split(
        Xtr_all, ytr_all, test_size=0.1, random_state=0, stratify=ytr_all)
    return Xtr, ytr, Xval, yval, Xte, yte


def train_snn_seed(seed, epochs, data, bs=256, lr=1e-3, reg=2e-4):
    Xtr, ytr, Xval, yval, Xte, yte = data
    torch.manual_seed(seed)
    model = LIFNet(seed=seed)                     # weight init depends on seed
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    best_val, best_state = 0.0, None
    for ep in range(epochs):
        model.train()
        for xb, yb in ts.batches(Xtr, ytr, bs, shuffle=True, seed=seed * 1000 + ep):
            opt.zero_grad()
            logits, mean_spikes = model(xb)
            (loss_fn(logits, yb) + reg * mean_spikes).backward()
            opt.step()
        val_acc, _ = ts.evaluate(model, Xval, yval)
        if val_acc >= best_val:
            best_val = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    test_acc, test_spk = ts.evaluate(model, Xte, yte)
    W1 = model.W1.detach().numpy().astype(np.float32)
    W2 = model.W2.detach().numpy().astype(np.float32)
    _, all_spikes = forward_reference(Xte, W1, W2, record=True)
    avg_synops = float(synops_from_spikes(Xte, all_spikes).mean())
    return dict(acc=test_acc, val=best_val, spikes=test_spk,
                synops=avg_synops,
                energy_uj=(avg_synops * E_AC + SNN_LEAK_OPS * E_MAC) * 1e6)


def train_cnn_seed(seed, epochs, data, bs=256, lr=1e-3):
    Xtr, ytr, Xval, yval, Xte, yte = data
    C, Tn = Xtr.shape[1], Xtr.shape[2]
    torch.manual_seed(seed)
    model = cb.CNN1D(c_in=C, t_in=Tn)             # layer init depends on global seed
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    best_val, best_state = 0.0, None
    for ep in range(epochs):
        model.train()
        for xb, yb in cb.batches(Xtr, ytr, bs, True, seed=seed * 1000 + ep):
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        val_acc = cb.evaluate(model, Xval, yval)
        if val_acc >= best_val:
            best_val = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    test_acc = cb.evaluate(model, Xte, yte)
    n_params = sum(p.numel() for p in model.parameters())
    n_macs = cb.count_macs(model, torch.from_numpy(Xte[:1]))
    return dict(acc=test_acc, val=best_val, params=n_params,
                macs=n_macs, energy_uj=n_macs * E_MAC * 1e6)


def _stat(name, unit, vals, fmt="{:.3f}"):
    a = np.asarray(vals, dtype=float)
    lo, hi = a.min(), a.max()
    print(f"  {name:16s} mean={fmt.format(a.mean())}{unit}  "
          f"std={fmt.format(a.std(ddof=1))}{unit}  "
          f"[{fmt.format(lo)}, {fmt.format(hi)}]  n={len(a)}")
    return dict(mean=float(a.mean()), std=float(a.std(ddof=1)),
                min=float(lo), max=float(hi), n=len(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--models", nargs="+", default=["snn", "cnn"],
                    choices=["snn", "cnn"])
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 1)    # speed; metrics are thread-invariant

    out = {"seeds": np.array(args.seeds), "epochs": args.epochs}

    if "snn" in args.models:
        data = snn_data()
        rows = []
        print(f"\n=== SNN, {len(args.seeds)} seeds x {args.epochs} epochs ===")
        for s in args.seeds:
            t0 = time.perf_counter()
            r = train_snn_seed(s, args.epochs, data)
            rows.append(r)
            print(f"[snn seed {s}] test_acc={r['acc']*100:.2f}%  "
                  f"spikes/inf={r['spikes']:.1f}  synops={r['synops']:.0f}  "
                  f"E={r['energy_uj']:.3f} uJ  ({time.perf_counter()-t0:.0f}s)")
        out["snn_acc"] = np.array([r["acc"] for r in rows])
        out["snn_spikes"] = np.array([r["spikes"] for r in rows])
        out["snn_synops"] = np.array([r["synops"] for r in rows])
        out["snn_energy_uj"] = np.array([r["energy_uj"] for r in rows])
        print("SNN summary:")
        _stat("test acc", "%", out["snn_acc"] * 100, "{:.2f}")
        _stat("spikes/inf", "", out["snn_spikes"], "{:.1f}")
        _stat("energy proxy", " uJ", out["snn_energy_uj"], "{:.3f}")

    if "cnn" in args.models:
        data = cnn_data()
        rows = []
        print(f"\n=== CNN, {len(args.seeds)} seeds x {args.epochs} epochs ===")
        for s in args.seeds:
            t0 = time.perf_counter()
            r = train_cnn_seed(s, args.epochs, data)
            rows.append(r)
            print(f"[cnn seed {s}] test_acc={r['acc']*100:.2f}%  "
                  f"params={r['params']}  MACs={r['macs']}  "
                  f"({time.perf_counter()-t0:.0f}s)")
        out["cnn_acc"] = np.array([r["acc"] for r in rows])
        print("CNN summary:")
        _stat("test acc", "%", out["cnn_acc"] * 100, "{:.2f}")

    np.savez(os.path.join(RESULTS, "variance.npz"), **out)
    print(f"\n[save] results/variance.npz")


if __name__ == "__main__":
    main()
