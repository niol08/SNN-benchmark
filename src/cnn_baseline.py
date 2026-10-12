"""
Conventional CNN baseline on the same prepared SHD tensor. This is the
non-spiking reference point: it sees the identical (T, C) binned data as the
SNN, but as a dense 1-D signal (channels-over-time) processed by a standard
Conv1d stack trained with back-prop.

Reports the CNN substrate row: accuracy, per-sample latency (single-thread),
MAC count and parameter count (its energy proxy -- converted to joules in
summary.py alongside the SNN synops).

Run under the MAIN venv:  venv/bin/python src/cnn_baseline.py [--epochs N]
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data", "shd_prepared.npz")
RESULTS = os.path.join(HERE, "..", "results")


class CNN1D(nn.Module):
    """1-D CNN over time; input (B, C, T) with C SHD channels as conv channels."""
    def __init__(self, c_in, t_in, n_classes=20):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(c_in, 32, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
        )
        flat = 64 * (t_in // 4)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(flat, 128), nn.ReLU(), nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def count_macs(model, sample):
    """Sum multiply-accumulates for one forward pass via hooks on Conv1d/Linear."""
    macs = {"n": 0}
    handles = []

    def conv_hook(m, inp, out):
        # L_out * out_ch * in_ch * kernel
        macs["n"] += out.shape[-1] * m.out_channels * m.in_channels * m.kernel_size[0]

    def lin_hook(m, inp, out):
        macs["n"] += m.in_features * m.out_features

    for m in model.modules():
        if isinstance(m, nn.Conv1d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(lin_hook))
    with torch.no_grad():
        model(sample)
    for h in handles:
        h.remove()
    return macs["n"]


def batches(X, y, bs, shuffle, seed=0):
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
    for xb, yb in batches(X, y, bs, shuffle=False):
        correct += (model(xb).argmax(1) == yb).sum().item()
    return correct / len(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    torch.manual_seed(0)
    torch.set_num_threads(os.cpu_count() or 1)

    d = np.load(DATA)
    # (N, T, C) -> (N, C, T) so channels are conv input channels
    Xtr_all = np.transpose(d["X_train"].astype(np.float32), (0, 2, 1))
    Xte = np.transpose(d["X_test"].astype(np.float32), (0, 2, 1))
    ytr_all, yte = d["y_train"], d["y_test"]
    C, Tn = Xtr_all.shape[1], Xtr_all.shape[2]
    Xtr, Xval, ytr, yval = train_test_split(
        Xtr_all, ytr_all, test_size=0.1, random_state=0, stratify=ytr_all)
    print(f"train={len(Xtr)}  val={len(Xval)}  test={len(Xte)}  input=(C={C}, T={Tn})")

    model = CNN1D(c_in=C, t_in=Tn)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    best_val, best_state = 0.0, None
    for ep in range(args.epochs):
        model.train()
        t0 = time.perf_counter()
        for xb, yb in batches(Xtr, ytr, args.bs, shuffle=True, seed=ep):
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        val_acc = evaluate(model, Xval, yval)
        print(f"epoch {ep+1:2d}/{args.epochs}  val_acc={val_acc*100:5.1f}%  "
              f"({time.perf_counter()-t0:.1f}s)")
        if val_acc >= best_val:
            best_val = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    test_acc = evaluate(model, Xte, yte)
    n_params = sum(p.numel() for p in model.parameters())
    n_macs = count_macs(model, torch.from_numpy(Xte[:1]))
    print(f"\nBEST val_acc={best_val*100:.1f}%   TEST acc={test_acc*100:.1f}%")
    print(f"params={n_params}  MACs/inference={n_macs}")

    # per-sample latency, single-thread for a fair edge-style number
    torch.set_num_threads(1)
    single = torch.from_numpy(Xte[:1])
    model.eval()
    with torch.no_grad():
        for _ in range(10):
            model(single)
        reps = 200
        t0 = time.perf_counter()
        for _ in range(reps):
            model(single)
        latency_ms = (time.perf_counter() - t0) / reps * 1000

    np.savez(os.path.join(RESULTS, "cnn_results.npz"),
             substrate="CNN (PyTorch)", acc=test_acc, latency_ms=latency_ms,
             n_macs=n_macs, n_params=n_params)
    print(f"[save] results/cnn_results.npz  latency/sample={latency_ms:.3f} ms")

    # Persist the trained float32 weights so the int8 exporter (hardware/export_cnn.py)
    # can quantize and deploy this exact model to the MCUs. Keys mirror the module
    # layout: features.0/3 = Conv1d, classifier.1/3 = Linear.  test_acc is stored so
    # the int8 export can report the quantization accuracy cost against this fp32 model.
    sd = model.state_dict()
    np.savez(os.path.join(RESULTS, "cnn_weights.npz"),
             conv1_w=sd["features.0.weight"].cpu().numpy(),
             conv1_b=sd["features.0.bias"].cpu().numpy(),
             conv2_w=sd["features.3.weight"].cpu().numpy(),
             conv2_b=sd["features.3.bias"].cpu().numpy(),
             fc1_w=sd["classifier.1.weight"].cpu().numpy(),
             fc1_b=sd["classifier.1.bias"].cpu().numpy(),
             fc2_w=sd["classifier.3.weight"].cpu().numpy(),
             fc2_b=sd["classifier.3.bias"].cpu().numpy(),
             test_acc=test_acc, c_in=C, t_in=Tn)
    print(f"[save] results/cnn_weights.npz  (fp32 weights for int8 MCU export)")


if __name__ == "__main__":
    main()
