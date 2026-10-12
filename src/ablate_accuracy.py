"""
Accuracy ablations for the shared SNN (reviewer item 7).

The reviewer asks whether the 42.4% is undertrained or a genuine floor of the
DELIBERATE simplifications, by ablating three of them ONE AT A TIME against the
seed-0 feed-forward LIF SNN baseline (H=128), everything else held fixed:

  baseline : binary input, L1 rate penalty reg=2e-4, max-over-time readout
  (a) no-L1        : reg = 0                       -- is the spike penalty hurting accuracy?
  (b) graded-input : event-count input (data/shd_graded.npz), per-channel z-scored
                     -- how much does the {0,1} binarisation cost?
  (c) sum-readout  : sum-over-time output membrane instead of max-over-time
                     -- is the max readout throwing away evidence?

Each ablation changes exactly one factor, so the accuracy delta is attributable.
To separate a real effect from seed noise we run every arm over the SAME small seed
set and report mean +/- std; the baseline is re-run here under identical conditions
(NOT read from the headline) so all arms are strictly comparable. Fixed test set and
train/val split (random_state=0), as everywhere else. Writes a SEPARATE file
(results/ablation.npz); never touches weights.npz or any canonical row.

Run under the MAIN venv:
    venv/bin/python src/ablate_accuracy.py --seeds 0 1 2 [--epochs 40]
(graded arm needs data/shd_graded.npz -- run src/prepare_shd_graded.py first.)
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

from lif_spec import N_CH, N_CLASSES, THRESHOLD, beta_hidden, beta_out
from model import spike_fn
import train_snn as ts

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data", "shd_prepared.npz")
GRADED = os.path.join(HERE, "..", "data", "shd_graded.npz")
RESULTS = os.path.join(HERE, "..", "results")

BETA_H = beta_hidden()
BETA_O = beta_out()


class AblatableFFSNN(nn.Module):
    """Feed-forward LIF (H=128) with a switchable readout. Same dynamics as model.LIFNet
    except `readout` in {"max","sum"} selects max-over-time vs sum-over-time output."""

    def __init__(self, H=128, seed=0, readout="max"):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.H = H
        self.readout = readout
        self.W1 = nn.Parameter(torch.randn(N_CH, H, generator=g) * 0.2)
        self.W2 = nn.Parameter(torch.randn(H, N_CLASSES, generator=g) * 0.05)

    def forward(self, x, return_spikes=False):
        B = x.shape[0]
        U = x.new_zeros(B, self.H)
        Vout = x.new_zeros(B, N_CLASSES)
        out_max = x.new_full((B, N_CLASSES), -1e9)
        out_sum = x.new_zeros(B, N_CLASSES)
        spike_total = x.new_zeros(())
        for t in range(x.shape[1]):
            U = BETA_H * U + x[:, t, :] @ self.W1
            S = spike_fn(U - THRESHOLD)
            U = U * (1.0 - S)
            Vout = BETA_O * Vout + S @ self.W2
            out_max = torch.maximum(out_max, Vout)
            out_sum = out_sum + Vout
            spike_total = spike_total + S.sum()
        logits = out_max if self.readout == "max" else out_sum
        return logits, spike_total / B


def train_arm(seed, epochs, data, reg, readout, bs=256, lr=1e-3):
    Xtr, ytr, Xval, yval, Xte, yte = data
    torch.manual_seed(seed)
    model = AblatableFFSNN(seed=seed, readout=readout)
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
    return dict(acc=test_acc, val=best_val, spikes=test_spk)


def binary_data():
    Xtr_all, ytr_all, Xte, yte = ts.load_data(limit=None)
    Xtr, Xval, ytr, yval = train_test_split(
        Xtr_all, ytr_all, test_size=0.1, random_state=0, stratify=ytr_all)
    return Xtr, ytr, Xval, yval, Xte, yte


def graded_data():
    """Event-count input, per-channel z-scored on TRAIN stats only (no leakage)."""
    d = np.load(GRADED)
    Xtr_all = d["X_train"].astype(np.float32)
    Xte = d["X_test"].astype(np.float32)
    ytr_all, yte = d["y_train"], d["y_test"]
    Xtr, Xval, ytr, yval = train_test_split(
        Xtr_all, ytr_all, test_size=0.1, random_state=0, stratify=ytr_all)
    mu = Xtr.mean(axis=(0, 1), keepdims=True)
    sd = Xtr.std(axis=(0, 1), keepdims=True) + 1e-6
    Xtr = (Xtr - mu) / sd
    Xval = (Xval - mu) / sd
    Xte = (Xte - mu) / sd
    return Xtr, ytr, Xval, yval, Xte, yte


def _stat(vals):
    a = np.asarray(vals, dtype=float) * 100
    return dict(mean=float(a.mean()), std=float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                min=float(a.min()), max=float(a.max()), n=len(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 1)
    bin_d = binary_data()

    # arm -> (data, reg, readout, needs_graded)
    arms = [
        ("baseline",     bin_d, 2e-4, "max", False),
        ("no-L1",        bin_d, 0.0,  "max", False),
        ("sum-readout",  bin_d, 2e-4, "sum", False),
    ]
    if os.path.exists(GRADED):
        arms.append(("graded-input", graded_data(), 2e-4, "max", True))
    else:
        print(f"[warn] {GRADED} missing -> skipping graded-input arm "
              f"(run src/prepare_shd_graded.py)")

    print(f"accuracy ablation: {len(args.seeds)} seeds x {args.epochs} epochs, "
          f"arms={[a[0] for a in arms]}")
    out = {"seeds": np.array(args.seeds), "epochs": args.epochs}
    summary = {}
    for name, data, reg, readout, _g in arms:
        accs, spks = [], []
        for s in args.seeds:
            t0 = time.perf_counter()
            r = train_arm(s, args.epochs, data, reg, readout)
            accs.append(r["acc"]); spks.append(r["spikes"])
            print(f"[{name:13s} seed {s}] acc={r['acc']*100:5.2f}%  "
                  f"spikes/inf={r['spikes']:6.1f}  ({time.perf_counter()-t0:.0f}s)")
        st = _stat(accs)
        summary[name] = st
        out[f"{name}_acc"] = np.array(accs)
        out[f"{name}_spikes"] = np.array(spks)
        print(f"  -> {name}: {st['mean']:.2f} +/- {st['std']:.2f}%  "
              f"[{st['min']:.2f}, {st['max']:.2f}]  n={st['n']}")

    base = summary["baseline"]
    print(f"\n=== deltas vs baseline ({base['mean']:.2f}%) ===")
    for name, st in summary.items():
        if name == "baseline":
            continue
        print(f"  {name:13s} {st['mean']:6.2f}%  delta={st['mean']-base['mean']:+.2f} pt")

    np.savez(os.path.join(RESULTS, "ablation.npz"), **out)
    print(f"\n[save] results/ablation.npz")


if __name__ == "__main__":
    main()
