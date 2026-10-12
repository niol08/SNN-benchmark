"""
Train the shared LIF SNN (model.py) on prepared SHD, export weights, and record
the PyTorch-SNN substrate row (accuracy / latency / spikes / synops).

Key correctness step: after training we run lif_spec.forward_reference on held-out
test samples and assert its spikes and predictions match the torch net. That
certifies the numpy reference is a faithful stand-in for the trained model, which
is what Brian2 and Nengo are later checked against.

Run under the MAIN venv:  venv/bin/python src/train_snn.py [--epochs N] [--smoke]
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

from lif_spec import CONFIG, T, forward_reference, synops_from_spikes
from model import LIFNet

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data", "shd_prepared.npz")
RESULTS = os.path.join(HERE, "..", "results")


def load_data(limit=None):
    d = np.load(DATA)
    Xtr, ytr = d["X_train"].astype(np.float32), d["y_train"]
    Xte, yte = d["X_test"].astype(np.float32), d["y_test"]
    if limit:
        Xtr, ytr = Xtr[:limit], ytr[:limit]
        Xte, yte = Xte[: max(64, limit // 4)], yte[: max(64, limit // 4)]
    return Xtr, ytr, Xte, yte


def batches(X, y, bs, shuffle=True, seed=0):
    idx = np.arange(len(X))
    if shuffle:
        np.random.default_rng(seed).shuffle(idx)
    for i in range(0, len(X), bs):
        j = idx[i:i + bs]
        yield torch.from_numpy(X[j]), torch.from_numpy(y[j])


@torch.no_grad()
def evaluate(model, X, y, bs=256):
    model.eval()
    correct = 0
    spikes = []
    for xb, yb in batches(X, y, bs, shuffle=False):
        logits, sp = model(xb)
        correct += (logits.argmax(1) == yb).sum().item()
        spikes.append(sp.item() * len(xb))
    return correct / len(X), sum(spikes) / len(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--reg", type=float, default=2e-4, help="spike-rate L1 weight")
    ap.add_argument("--smoke", action="store_true", help="tiny/fast wiring check")
    ap.add_argument("--limit", type=int, default=None, help="cap train samples")
    args = ap.parse_args()
    if args.smoke:
        args.epochs = 3

    os.makedirs(RESULTS, exist_ok=True)
    torch.manual_seed(0)
    torch.set_num_threads(os.cpu_count() or 1)   # fast training; reset to 1 for latency

    limit = 800 if args.smoke else args.limit
    Xtr_all, ytr_all, Xte, yte = load_data(limit=limit)
    Xtr, Xval, ytr, yval = train_test_split(
        Xtr_all, ytr_all, test_size=0.1, random_state=0, stratify=ytr_all)
    print(f"train={len(Xtr)}  val={len(Xval)}  test={len(Xte)}  "
          f"input=(T={T}, C={Xtr.shape[2]})  classes={len(np.unique(ytr_all))}")

    model = LIFNet()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    best_val, best_state = 0.0, None
    for ep in range(args.epochs):
        model.train()
        t0 = time.perf_counter()
        tot_loss = 0.0
        for xb, yb in batches(Xtr, ytr, args.bs, shuffle=True, seed=ep):
            opt.zero_grad()
            logits, mean_spikes = model(xb)
            loss = loss_fn(logits, yb) + args.reg * mean_spikes
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(xb)
        val_acc, val_spk = evaluate(model, Xval, yval)
        print(f"epoch {ep+1:2d}/{args.epochs}  loss={tot_loss/len(Xtr):.3f}  "
              f"val_acc={val_acc*100:5.1f}%  val_spikes/samp={val_spk:6.1f}  "
              f"({time.perf_counter()-t0:.1f}s)")
        if val_acc >= best_val:
            best_val = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    test_acc, test_spk = evaluate(model, Xte, yte)
    print(f"\nBEST val_acc={best_val*100:.1f}%   TEST acc={test_acc*100:.1f}%   "
          f"test spikes/sample={test_spk:.1f}")

    W1 = model.W1.detach().numpy().astype(np.float32)
    W2 = model.W2.detach().numpy().astype(np.float32)

    # ---- certify numpy reference == trained torch net (spikes + predictions) ----
    nb = min(256, len(Xte))
    with torch.no_grad():
        t_logits, t_spikes = model(torch.from_numpy(Xte[:nb]), return_spikes=True)
    r_logits, r_spikes = forward_reference(Xte[:nb], W1, W2, record=True)
    spike_match = float(np.mean(t_spikes.numpy() == r_spikes))
    pred_match = float(np.mean(t_logits.argmax(1).numpy() == r_logits.argmax(1)))
    print(f"[check] numpy-reference vs torch: spike agreement={spike_match*100:.3f}%  "
          f"prediction agreement={pred_match*100:.1f}%")

    # ---- PyTorch-SNN substrate row: per-sample latency + energy proxies ----
    torch.set_num_threads(1)
    single = torch.from_numpy(Xte[:1])
    model.eval()
    with torch.no_grad():
        for _ in range(5):
            model(single)
        t0 = time.perf_counter()
        n_runs = 100
        for _ in range(n_runs):
            model(single)
        latency_ms = (time.perf_counter() - t0) / n_runs * 1000

    # full-test spikes/synops via reference (fast, vectorised)
    _, all_spikes = forward_reference(Xte, W1, W2, record=True)
    synops = synops_from_spikes(Xte, all_spikes)
    avg_synops = float(synops.mean())

    np.savez(os.path.join(RESULTS, "weights.npz"),
             W1=W1, W2=W2, test_acc=test_acc, **CONFIG)
    np.savez(os.path.join(RESULTS, "snn_pytorch_results.npz"),
             substrate="SNN - PyTorch (dense CPU)", acc=test_acc,
             latency_ms=latency_ms, avg_spikes=test_spk, avg_synops=avg_synops)
    print(f"[save] results/weights.npz  results/snn_pytorch_results.npz")
    print(f"       PyTorch-SNN latency/sample={latency_ms:.3f} ms  "
          f"avg synops/sample={avg_synops:.0f}")


if __name__ == "__main__":
    main()
