"""
Software experiments added in the third review round. None of them touches the
frozen headline model or any file read by the paper's main tables.

  causal   A parameter-matched CAUSAL non-spiking control (5 seeds): the same
           70 -> 128 -> 20 leaky network and max-over-time readout as the SNN, but
           with the spike and reset replaced by a ReLU, so the only change is
           "no spiking". Equivalently, a ReLU classifier over exponentially
           decaying channel traces. -> results/causal_control.npz
  counts   The graded-input ablation split in two (3 seeds): raw event counts,
           and counts divided by each channel's training standard deviation.
           Neither subtracts a mean, so zero bins stay zero.
           -> results/ablation_counts.npz
  speaker  Checkpoint selection on a speaker-disjoint validation split (one
           training speaker held out), against the canonical utterance split,
           for the SNN and the CNN at seed 0. Records validation accuracy per
           epoch. -> results/speaker_val.json
  widths   The feed-forward width sweep repeated over seeds 1-4 (seed 0 is in
           pareto.npz). -> results/width_seeds.npz

Run under the MAIN venv:
    venv/bin/python src/review_controls.py causal counts speaker widths
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

from lif_spec import N_CH, N_CLASSES, T, beta_hidden, beta_out
from energy import E_MAC, E_AC
import pareto_sweep as ps
import ablate_accuracy as ab
import train_snn as ts
from cnn_baseline import CNN1D, batches as cnn_batches, evaluate as cnn_evaluate

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
H = 128
SEEDS5 = [0, 1, 2, 3, 4]
SEEDS3 = [0, 1, 2]


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ causal --
class CausalANN(nn.Module):
    """U_t = b_h U_{t-1} + x_t W1 ; h_t = ReLU(U_t) ; V_t = b_o V_{t-1} + h_t W2."""
    kind = "causal-ann"

    def __init__(self, H, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.H = H
        self.W1 = nn.Parameter(torch.randn(N_CH, H, generator=g) * 0.2)
        self.W2 = nn.Parameter(torch.randn(H, N_CLASSES, generator=g) * 0.05)

    def forward(self, x, return_act=False):
        B = x.shape[0]
        U = x.new_zeros(B, self.H)
        V = x.new_zeros(B, N_CLASSES)
        out_max = x.new_full((B, N_CLASSES), -1e9)
        total = x.new_zeros(())
        nnz = x.new_zeros(B)
        for t in range(x.shape[1]):
            U = beta_hidden() * U + x[:, t, :] @ self.W1
            h = torch.relu(U)
            V = beta_out() * V + h @ self.W2
            out_max = torch.maximum(out_max, V)
            total = total + h.sum()             # same activity penalty as the SNN
            nnz = nnz + (h > 0).sum(1)
        if return_act:
            return out_max, nnz
        return out_max, total / B


@torch.no_grad()
def causal_ops(model, X, bs=256):
    """Mean per-utterance input ACs and non-zero hidden activations."""
    model.eval()
    n_in = n_act = 0.0
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs])
        _, nnz = model(xb, return_act=True)
        n_in += float(xb.sum())
        n_act += float(nnz.sum())
    return n_in / len(X), n_act / len(X)


def run_causal():
    data = ps.snn_data()
    Xte = data[4]
    rows = []
    for s in SEEDS5:
        t0 = time.perf_counter()
        torch.manual_seed(s)
        m = CausalANN(H, seed=s)
        acc, val = ps.train(m, data, 40, s)
        n_in, n_act = causal_ops(m, Xte)
        # input: binary events -> accumulates, exactly as for the SNN;
        # hidden -> output: graded activations -> one MAC per weight of each
        # non-zero activation; plus the same (H+K)T per-step updates.
        e_sparse = (n_in * H * E_AC + n_act * N_CLASSES * E_MAC
                    + ps.NEURON_UPDATES(H) * E_MAC) * 1e6
        e_dense = (n_in * H * E_AC + H * N_CLASSES * T * E_MAC
                   + ps.NEURON_UPDATES(H) * E_MAC) * 1e6
        rows.append((acc, val, n_in, n_act, e_sparse, e_dense))
        log(f"[causal seed {s}] acc={acc*100:.2f}%  nonzero act/utt={n_act:.0f} "
            f"({100*n_act/(H*T):.1f}%)  E={e_sparse:.3f} uJ (dense {e_dense:.3f})  "
            f"({time.perf_counter()-t0:.0f}s)")
    a = np.array(rows)
    np.savez(os.path.join(RESULTS, "causal_control.npz"), seeds=np.array(SEEDS5),
             acc=a[:, 0], val=a[:, 1], in_events=a[:, 2], nonzero_act=a[:, 3],
             energy_uj=a[:, 4], energy_dense_uj=a[:, 5],
             params=H * N_CH + H * N_CLASSES)
    log(f"causal: acc {a[:,0].mean()*100:.2f} +/- {a[:,0].std(ddof=1)*100:.2f}%  "
        f"E {a[:,4].mean():.3f} uJ")


# ------------------------------------------------------------------ counts --
def count_data(scale_only):
    d = np.load(ab.GRADED)
    Xtr_all = d["X_train"].astype(np.float32)
    Xte = d["X_test"].astype(np.float32)
    ytr_all, yte = d["y_train"], d["y_test"]
    Xtr, Xval, ytr, yval = train_test_split(
        Xtr_all, ytr_all, test_size=0.1, random_state=0, stratify=ytr_all)
    if scale_only:
        sd = Xtr.std(axis=(0, 1), keepdims=True) + 1e-6   # train stats only
        Xtr, Xval, Xte = Xtr / sd, Xval / sd, Xte / sd
    return Xtr, ytr, Xval, yval, Xte, yte


def run_counts():
    out = {"seeds": np.array(SEEDS3)}
    for name, scale in (("raw-counts", False), ("scaled-counts", True)):
        data = count_data(scale)
        nz = float((data[4] != 0).reshape(len(data[4]), -1).sum(1).mean())
        accs, spks = [], []
        for s in SEEDS3:
            t0 = time.perf_counter()
            r = ab.train_arm(s, 40, data, 2e-4, "max")
            accs.append(r["acc"]); spks.append(r["spikes"])
            log(f"[{name} seed {s}] acc={r['acc']*100:.2f}%  spikes={r['spikes']:.0f}  "
                f"({time.perf_counter()-t0:.0f}s)")
        sp = float(np.mean(spks))
        # graded inputs need a multiply per non-zero cell and hidden neuron
        e = (nz * H * E_MAC + sp * N_CLASSES * E_AC + ps.NEURON_UPDATES(H) * E_MAC) * 1e6
        out[f"{name}_acc"] = np.array(accs)
        out[f"{name}_spikes"] = np.array(spks)
        out[f"{name}_nonzero_cells"] = nz
        out[f"{name}_energy_uj"] = e
        log(f"  -> {name}: {np.mean(accs)*100:.2f} +/- {np.std(accs, ddof=1)*100:.2f}%  "
            f"E~{e:.3f} uJ")
    np.savez(os.path.join(RESULTS, "ablation_counts.npz"), **out)


# ----------------------------------------------------------------- speaker --
def speaker_split():
    import h5py
    with h5py.File(os.path.join(ROOT, "data", "shd_train.h5")) as f:
        spk = np.asarray(f["extra"]["speaker"])
    ids, n = np.unique(spk, return_counts=True)
    held = int(ids[np.argmin(np.abs(n / len(spk) - 0.10))])   # closest to 10%
    return spk != held, held, float((spk == held).mean())


def train_snn_curve(Xtr, ytr, Xval, yval, Xte, yte, seed=0, epochs=40):
    torch.manual_seed(seed)
    m = ps.FFSNN(H, seed=seed)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    lf = nn.CrossEntropyLoss()
    curve, best, best_ep, state = [], -1.0, -1, None
    for ep in range(epochs):
        m.train()
        for xb, yb in ts.batches(Xtr, ytr, 256, shuffle=True, seed=seed * 1000 + ep):
            opt.zero_grad()
            lo, sp = m(xb)
            (lf(lo, yb) + 2e-4 * sp).backward()
            opt.step()
        v, _ = ts.evaluate(m, Xval, yval)
        curve.append(v)
        if v >= best:
            best, best_ep = v, ep + 1
            state = {k: t.detach().clone() for k, t in m.state_dict().items()}
    m.load_state_dict(state)
    return dict(test=ts.evaluate(m, Xte, yte)[0], best_val=best, best_epoch=best_ep,
                val_curve=curve)


def train_cnn_curve(Xtr, ytr, Xval, yval, Xte, yte, seed=0, epochs=40):
    tr = lambda X: np.transpose(X, (0, 2, 1)).copy()
    Xtr, Xval, Xte = tr(Xtr), tr(Xval), tr(Xte)
    torch.manual_seed(seed)
    m = CNN1D(c_in=Xtr.shape[1], t_in=Xtr.shape[2])
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    lf = nn.CrossEntropyLoss()
    curve, best, best_ep, state = [], -1.0, -1, None
    for ep in range(epochs):
        m.train()
        for xb, yb in cnn_batches(Xtr, ytr, 256, shuffle=True, seed=ep):
            opt.zero_grad()
            lf(m(xb), yb).backward()
            opt.step()
        v = cnn_evaluate(m, Xval, yval)
        curve.append(v)
        if v >= best:
            best, best_ep = v, ep + 1
            state = {k: t.detach().clone() for k, t in m.state_dict().items()}
    m.load_state_dict(state)
    return dict(test=cnn_evaluate(m, Xte, yte), best_val=best, best_epoch=best_ep,
                val_curve=curve)


def run_speaker():
    Xtr_all, ytr_all, Xte, yte = ts.load_data(limit=None)
    keep, held, frac = speaker_split()
    canon = train_test_split(Xtr_all, ytr_all, test_size=0.1, random_state=0,
                             stratify=ytr_all)
    splits = {
        "utterance": (canon[0], canon[2], canon[1], canon[3]),
        "speaker": (Xtr_all[keep], ytr_all[keep], Xtr_all[~keep], ytr_all[~keep]),
    }
    res = {"held_out_speaker": held, "held_out_fraction": frac}
    for name, (Xtr, ytr, Xv, yv) in splits.items():
        for model, fn in (("snn", train_snn_curve), ("cnn", train_cnn_curve)):
            t0 = time.perf_counter()
            r = fn(Xtr, ytr, Xv, yv, Xte, yte)
            res[f"{model}_{name}"] = r
            log(f"[speaker check] {model} / {name} validation: test={r['test']*100:.2f}%  "
                f"best epoch {r['best_epoch']}  best val {r['best_val']*100:.1f}%  "
                f"({time.perf_counter()-t0:.0f}s)")
    with open(os.path.join(RESULTS, "speaker_val.json"), "w") as f:
        json.dump(res, f, indent=1)


# ------------------------------------------------------------------ widths --
def run_widths():
    data = ps.snn_data()
    Xte = data[4]
    p = np.load(os.path.join(RESULTS, "pareto.npz"), allow_pickle=True)
    widths = [32, 64, 256, 512]
    acc = np.zeros((len(widths), 5))
    en = np.zeros((len(widths), 5))
    for i, Hw in enumerate(widths):
        j = [k for k, (kind, h) in enumerate(zip(p["kinds"], p["H"]))
             if kind == "ff-snn" and h == Hw][0]
        acc[i, 0], en[i, 0] = p["acc"][j], p["energy_uj"][j]
        for s in (1, 2, 3, 4):
            t0 = time.perf_counter()
            torch.manual_seed(s)
            m = ps.FFSNN(Hw, seed=s)
            a, _ = ps.train(m, data, 40, s)
            ops = ps.snn_synops(m, Xte)
            acc[i, s] = a
            en[i, s] = (ops * E_AC + ps.NEURON_UPDATES(Hw) * E_MAC) * 1e6
            log(f"[width H={Hw} seed {s}] acc={a*100:.2f}%  E={en[i, s]:.3f} uJ  "
                f"({time.perf_counter()-t0:.0f}s)")
        np.savez(os.path.join(RESULTS, "width_seeds.npz"), widths=np.array(widths),
                 seeds=np.array(SEEDS5), acc=acc, energy_uj=en, done=i + 1)


def main():
    torch.set_num_threads(os.cpu_count() or 1)
    jobs = {"causal": run_causal, "counts": run_counts, "speaker": run_speaker,
            "widths": run_widths}
    for name in sys.argv[1:]:
        log(f"=== {name} ===")
        jobs[name]()
    log("=== all done ===")


if __name__ == "__main__":
    main()
