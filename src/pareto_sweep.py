"""
Accuracy-energy Pareto sweep + numeric-format sensitivity, all SELF-CONTAINED so it
never disturbs the canonical seed-0 artifacts (weights.npz, the per-substrate rows).
Mirrors variance_seeds.py's discipline: the test set and the train/val split are held
fixed (random_state=0), only the architecture changes.

It answers two reviewer questions the headline single model cannot:

  1. "Is the SNN on a good accuracy-energy frontier, or just one point?"  -> trains
     feed-forward LIF SNNs at several hidden widths H, a recurrent LIF SNN at H=128
     (adds a hidden->hidden weight), and a param-matched NON-spiking MLP on
     time-summed events (what the SNN's parameter budget buys WITHOUT spiking
     sparsity). Each yields (accuracy, params, synops/MACs, corrected energy proxy).

  2. "Does int8-quantising the CNN erase the SNN's energy edge?"  -> a numeric-FORMAT
     sensitivity table (no training): the shared CNN and SNN under fp32 vs int8
     per-op energy (Horowitz 45 nm). The point is that the ratio is preserved only
     when BOTH sides use the same format; quantising one side alone is not like-for-
     like.

Run under the MAIN venv:  venv/bin/python src/pareto_sweep.py [--epochs 40]
Writes results/pareto.npz + prints tables. Does NOT touch weights.npz or any
per-substrate results file.
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

from lif_spec import N_CH, N_CLASSES, T, THRESHOLD, beta_hidden, beta_out
from model import spike_fn
from energy import E_MAC, E_AC, E_MAC_INT8, E_AC_INT8
import train_snn as ts

HERE = os.path.dirname(__file__)
RESULTS = os.path.join(HERE, "..", "results")

BETA_H = beta_hidden()
BETA_O = beta_out()

# per-step neuron ("leak") updates are activity-independent: (H + K) * T MAC-equiv.
NEURON_UPDATES = lambda H: (H + N_CLASSES) * T


def rate_mlp_energy_uj(H):
    """One MAC per weight, plus building the histogram: one accumulate for every
    cell of the T x C input tensor (the dense, i.e. conservative, count)."""
    macs = N_CH * H + H * N_CLASSES
    return (macs * E_MAC + T * N_CH * E_AC) * 1e6


# --------------------------------------------------------------------------- models
class FFSNN(nn.Module):
    """Feed-forward LIF, configurable hidden width. Identical dynamics to model.LIFNet."""
    kind = "ff-snn"

    def __init__(self, H, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.H = H
        self.W1 = nn.Parameter(torch.randn(N_CH, H, generator=g) * 0.2)
        self.W2 = nn.Parameter(torch.randn(H, N_CLASSES, generator=g) * 0.05)

    def forward(self, x, return_spikes=False):
        B = x.shape[0]
        U = x.new_zeros(B, self.H)
        Vout = x.new_zeros(B, N_CLASSES)
        out_max = x.new_full((B, N_CLASSES), -1e9)
        spike_total = x.new_zeros(())
        rec = [] if return_spikes else None
        for t in range(x.shape[1]):
            U = BETA_H * U + x[:, t, :] @ self.W1
            S = spike_fn(U - THRESHOLD)
            U = U * (1.0 - S)
            Vout = BETA_O * Vout + S @ self.W2
            out_max = torch.maximum(out_max, Vout)
            spike_total = spike_total + S.sum()
            if return_spikes:
                rec.append(S.detach())
        if return_spikes:
            return out_max, torch.stack(rec, dim=1)
        return out_max, spike_total / B


class RecSNN(nn.Module):
    """LIF with a hidden->hidden recurrent weight fed by the previous step's spikes."""
    kind = "rec-snn"

    def __init__(self, H, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.H = H
        self.W1 = nn.Parameter(torch.randn(N_CH, H, generator=g) * 0.2)
        self.Wr = nn.Parameter(torch.randn(H, H, generator=g) * (0.2 / H ** 0.5))
        self.W2 = nn.Parameter(torch.randn(H, N_CLASSES, generator=g) * 0.05)

    def forward(self, x, return_spikes=False):
        B = x.shape[0]
        U = x.new_zeros(B, self.H)
        S = x.new_zeros(B, self.H)
        Vout = x.new_zeros(B, N_CLASSES)
        out_max = x.new_full((B, N_CLASSES), -1e9)
        spike_total = x.new_zeros(())
        rec = [] if return_spikes else None
        for t in range(x.shape[1]):
            U = BETA_H * U + x[:, t, :] @ self.W1 + S @ self.Wr
            S = spike_fn(U - THRESHOLD)
            U = U * (1.0 - S)
            Vout = BETA_O * Vout + S @ self.W2
            out_max = torch.maximum(out_max, Vout)
            spike_total = spike_total + S.sum()
            if return_spikes:
                rec.append(S.detach())
        if return_spikes:
            return out_max, torch.stack(rec, dim=1)
        return out_max, spike_total / B


class RateMLP(nn.Module):
    """Non-spiking param-matched control: sum spikes over time -> MLP(C -> Hh -> K)."""
    kind = "rate-mlp"

    def __init__(self, Hh, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.H = Hh
        self.net = nn.Sequential(
            nn.Linear(N_CH, Hh), nn.ReLU(), nn.Linear(Hh, N_CLASSES))

    def forward(self, x, return_spikes=False):
        logits = self.net(x.sum(dim=1))          # (B, C) event-count code
        dummy = x.new_zeros(())
        if return_spikes:
            return logits, None
        return logits, dummy


# --------------------------------------------------------------------- train / count
def train(model, data, epochs, seed, bs=256, lr=1e-3, reg=2e-4):
    Xtr, ytr, Xval, yval, Xte, yte = data
    is_snn = model.kind != "rate-mlp"
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    best_val, best_state = 0.0, None
    for ep in range(epochs):
        model.train()
        for xb, yb in ts.batches(Xtr, ytr, bs, shuffle=True, seed=seed * 1000 + ep):
            opt.zero_grad()
            logits, mean_spikes = model(xb)
            loss = loss_fn(logits, yb) + (reg * mean_spikes if is_snn else 0.0)
            loss.backward()
            opt.step()
        val_acc, _ = ts.evaluate(model, Xval, yval)
        if val_acc >= best_val:
            best_val = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    test_acc, _ = ts.evaluate(model, Xte, yte)
    return test_acc, best_val


@torch.no_grad()
def snn_synops(model, X, bs=256):
    """Mean per-sample synops: in_spikes*H + hid_spikes*K (+ hid_spikes*H if recurrent)."""
    model.eval()
    tot = 0.0
    rec_extra = isinstance(model, RecSNN)
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs])
        _, sp = model(xb, return_spikes=True)          # (b, T, H)
        in_spk = xb.reshape(len(xb), -1).sum(1).numpy()
        hid_spk = sp.reshape(len(xb), -1).sum(1).numpy()
        syn = in_spk * model.H + hid_spk * N_CLASSES
        if rec_extra:
            syn = syn + hid_spk * model.H
        tot += float(syn.sum())
    return tot / len(X)


def snn_data():
    Xtr_all, ytr_all, Xte, yte = ts.load_data(limit=None)
    Xtr, Xval, ytr, yval = train_test_split(
        Xtr_all, ytr_all, test_size=0.1, random_state=0, stratify=ytr_all)
    return Xtr, ytr, Xval, yval, Xte, yte


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--widths", type=int, nargs="+", default=[32, 64, 128, 256, 512])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 1)
    data = snn_data()
    Xte = data[4]
    print(f"pareto sweep: {args.epochs} epochs/model, test={len(Xte)}, "
          f"widths={args.widths}")

    configs = [("ff-snn", FFSNN, h) for h in args.widths]
    configs += [("rec-snn", RecSNN, 128), ("rate-mlp", RateMLP, 128)]

    rows = []
    for kind, cls, H in configs:
        torch.manual_seed(args.seed)
        model = cls(H, seed=args.seed)
        t0 = time.perf_counter()
        acc, val = train(model, data, args.epochs, args.seed)
        params = n_params(model)
        if kind == "rate-mlp":
            macs = N_CH * H + H * N_CLASSES
            energy_uj = rate_mlp_energy_uj(H)
            ops, ops_kind = macs, "MAC"
        else:
            ops = snn_synops(model, Xte)
            energy_uj = (ops * E_AC + NEURON_UPDATES(H) * E_MAC) * 1e6
            ops_kind = "synop"
        rows.append(dict(kind=kind, H=H, params=params, acc=acc, val=val,
                         ops=ops, ops_kind=ops_kind, energy_uj=energy_uj))
        print(f"[{kind:8s} H={H:4d}] acc={acc*100:5.2f}%  params={params:6d}  "
              f"{ops_kind}={ops:>10,.0f}  E={energy_uj:.3f} uJ  "
              f"({time.perf_counter()-t0:.0f}s)")

    # ------------------------------------------------ numeric-format sensitivity
    print("\nNumeric-format sensitivity (no training; Horowitz 45 nm fp32 vs int8):")
    cnn = np.load(os.path.join(RESULTS, "cnn_results.npz"))
    snn = np.load(os.path.join(RESULTS, "snn_pytorch_results.npz"))
    cnn_macs = float(cnn["n_macs"])
    snn_syn = float(snn["avg_synops"])
    snn_leak = NEURON_UPDATES(128)
    fmt = {
        "fp32": dict(cnn=cnn_macs * E_MAC,
                     snn=snn_syn * E_AC + snn_leak * E_MAC),
        "int8": dict(cnn=cnn_macs * E_MAC_INT8,
                     snn=snn_syn * E_AC_INT8 + snn_leak * E_MAC_INT8),
    }
    sens = {}
    for f, e in fmt.items():
        ratio = e["cnn"] / e["snn"]
        sens[f] = dict(cnn_uj=e["cnn"] * 1e6, snn_uj=e["snn"] * 1e6, ratio=ratio)
        print(f"  {f}: CNN={e['cnn']*1e6:8.4f} uJ  SNN={e['snn']*1e6:8.4f} uJ  "
              f"ratio={ratio:5.1f}x")
    # the one-sided case a reviewer worried about: int8 CNN vs fp32 SNN
    mixed = fmt["int8"]["cnn"] / fmt["fp32"]["snn"]
    print(f"  MIXED (int8 CNN vs fp32 SNN, NOT like-for-like): ratio={mixed:.1f}x")

    # --------------------------------------------------------------------- save
    out = dict(
        kinds=np.array([r["kind"] for r in rows]),
        H=np.array([r["H"] for r in rows]),
        params=np.array([r["params"] for r in rows]),
        acc=np.array([r["acc"] for r in rows]),
        val=np.array([r["val"] for r in rows]),
        ops=np.array([r["ops"] for r in rows], dtype=float),
        ops_kind=np.array([r["ops_kind"] for r in rows]),
        energy_uj=np.array([r["energy_uj"] for r in rows], dtype=float),
        epochs=args.epochs, seed=args.seed,
        sens_fp32_cnn_uj=sens["fp32"]["cnn_uj"], sens_fp32_snn_uj=sens["fp32"]["snn_uj"],
        sens_fp32_ratio=sens["fp32"]["ratio"],
        sens_int8_cnn_uj=sens["int8"]["cnn_uj"], sens_int8_snn_uj=sens["int8"]["snn_uj"],
        sens_int8_ratio=sens["int8"]["ratio"], sens_mixed_ratio=mixed,
    )
    np.savez(os.path.join(RESULTS, "pareto.npz"), **out)
    print(f"\n[save] results/pareto.npz")


if __name__ == "__main__":
    main()
