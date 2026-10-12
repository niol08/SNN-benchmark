"""
Export the trained shared SNN (results/weights.npz) as a fixed-point INT8 model to a
C header (hardware/snn8_dut/model_snn8.h) -- the second half of the reviewers' "int8
variants of BOTH models on the same boards" ask.

Why this matters on the RP2040 (Pico): the float32 SNN runs in SOFT-FLOAT there (no
FPU) and is ~9x slower than on the ESP32-S3. An integer LIF has no floating point in
its datapath, so it should recover most of that gap -- a directly measurable claim.

Fixed-point LIF (Q16 state; bit-identical to the firmware kernel):
  * W1 quantized per HIDDEN column, W2 per OUTPUT column, symmetric int8 [-127,127].
  * membrane state U, Vout held as int64 in Q16 (real = fixed / 2^16).
  * leak is a fixed-point multiply:  U <- (U * BETA_H_Q + 2^15) >> 16   (round-half-up).
  * input current: U += W1SCALE_Q[h] * (sum of W1q[c][h] over active input channels c),
    where W1SCALE_Q[h] = round(scale_w1[h] * 2^16); likewise Vout with W2SCALE_Q[k].
  * threshold: U >= 2^16 (real 1.0) -> spike, U <- 0.
  * prediction = argmax over max-across-time of Vout.

The SAME integer arithmetic is implemented in numpy (`int8_lif` here) and in the
firmware, so the device reproduces this reference's predictions bit-for-bit (the
fidelity gate). We report the int8-vs-fp32 accuracy cost against the certified fp32
reference (lif_spec.forward_reference, 42.4%).

Run under the MAIN venv:  venv/bin/python hardware/export_snn_int8.py [--n 50]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from lif_spec import (
    N_CH, N_HIDDEN, N_CLASSES, T, THRESHOLD,
    beta_hidden, beta_out, forward_reference,
)

HERE = os.path.dirname(__file__)
RESULTS = os.path.join(HERE, "..", "results")
DATA = os.path.join(HERE, "..", "data", "shd_prepared.npz")
# Emitted into BOTH int8 SNN sketch folders so each is self-contained and always in
# sync: the dense kernel (snn8_dut) and the event-driven early-stop kernel
# (snn_event_dut) share identical weights and the same verification set / VS_REF_PRED.
OUTS = [
    os.path.join(HERE, "snn8_dut", "model_snn8.h"),
    os.path.join(HERE, "snn_event_dut", "model_snn8.h"),
]

QMAX = 127
Q = 16                       # fractional bits for the Q16 fixed-point state
ONE = 1 << Q                 # real 1.0 in Q16  (== threshold in fixed point)
HALF = 1 << (Q - 1)          # rounding constant for the fixed-point multiply


def quantize_cols(w):
    """w (in, out) -> (int8 Wq, float scale[out]).  Symmetric, per output column."""
    scale = np.abs(w).max(axis=0) / QMAX
    scale[scale == 0] = 1.0
    Wq = np.round(w / scale[None, :]).clip(-QMAX, QMAX).astype(np.int8)
    return Wq, scale


def int8_lif(X, W1q, W2q, w1s_q, w2s_q, beta_h_q, beta_o_q):
    """Batched fixed-point LIF, bit-identical to the firmware kernel.
    X (B,T,C) binary; returns (pred[B], spikes[B]).  All state is int64 Q16."""
    B = X.shape[0]
    Xi = X.astype(np.int64)
    W1i, W2i = W1q.astype(np.int64), W2q.astype(np.int64)
    w1s = w1s_q.astype(np.int64)[None, :]           # (1,H)
    w2s = w2s_q.astype(np.int64)[None, :]           # (1,K)
    U = np.zeros((B, N_HIDDEN), dtype=np.int64)
    Vout = np.zeros((B, N_CLASSES), dtype=np.int64)
    out_max = np.full((B, N_CLASSES), -(1 << 62), dtype=np.int64)
    spikes = np.zeros(B, dtype=np.int64)
    for t in range(T):
        acc1 = Xi[:, t, :] @ W1i                    # (B,H) int64 sum of int8 rows
        U = ((U * beta_h_q + HALF) >> Q) + w1s * acc1
        S = (U >= ONE)
        spikes += S.sum(axis=1)
        U = np.where(S, 0, U)
        acc2 = S.astype(np.int64) @ W2i             # (B,K)
        Vout = ((Vout * beta_o_q + HALF) >> Q) + w2s * acc2
        out_max = np.maximum(out_max, Vout)
    return out_max.argmax(axis=1), spikes


def c_i8_2d(name, arr):
    rows, cols = arr.shape
    lines = [f"const int8_t {name}[{rows}][{cols}] = {{"]
    for r in range(rows):
        lines.append("  {" + ",".join(str(int(v)) for v in arr[r]) + "},")
    lines.append("};")
    return "\n".join(lines)


def c_i32_1d(name, arr):
    return f"const int32_t {name}[{len(arr)}] = {{{', '.join(str(int(v)) for v in arr)}}};"


def c_u8_1d(name, arr):
    return f"const uint8_t {name}[{len(arr)}] = {{{', '.join(str(int(v)) for v in arr)}}};"


def c_u16_1d(name, arr):
    return f"const uint16_t {name}[{len(arr)}] = {{{', '.join(str(int(v)) for v in arr)}}};"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="verification samples to embed")
    args = ap.parse_args()

    w = np.load(os.path.join(RESULTS, "weights.npz"))
    W1, W2 = w["W1"].astype(np.float64), w["W2"].astype(np.float64)
    d = np.load(DATA)
    Xte = d["X_test"].astype(np.float64)
    yte = d["y_test"]

    # fp32 baseline (certified reference) for the accuracy-cost comparison
    ref_logits, _ = forward_reference(Xte, W1.astype(np.float32), W2.astype(np.float32),
                                      record=False)
    fp32_pred = ref_logits.argmax(1)
    fp32_acc = (fp32_pred == yte).mean()

    # quantize
    W1q, s1 = quantize_cols(W1)                      # per hidden column
    W2q, s2 = quantize_cols(W2)                      # per output column
    beta_h_q = int(round(beta_hidden() * ONE))
    beta_o_q = int(round(beta_out() * ONE))
    w1s_q = np.round(s1 * ONE).astype(np.int64)      # W1SCALE_Q[h]
    w2s_q = np.round(s2 * ONE).astype(np.int64)      # W2SCALE_Q[k]
    assert abs(THRESHOLD - 1.0) < 1e-9, "fixed-point path assumes threshold 1.0"

    # int8 accuracy on the full test set
    i8_pred, _ = int8_lif(Xte, W1q, W2q, w1s_q, w2s_q, beta_h_q, beta_o_q)
    int8_acc = (i8_pred == yte).mean()
    agree_fp = (i8_pred == fp32_pred).mean()
    print(f"[int8 SNN] test acc = {int8_acc*100:.2f}%   "
          f"(fp32 {fp32_acc*100:.2f}%, quant cost {(fp32_acc-int8_acc)*100:+.2f} pts, "
          f"argmax agreement w/ fp32 {agree_fp*100:.1f}%)")

    # verification set: reuse the sparse (count, channel) encoding
    nv = min(args.n, len(Xte))
    Xv, yv = Xte[:nv], yte[:nv]
    ref_pred, _ = int8_lif(Xv, W1q, W2q, w1s_q, w2s_q, beta_h_q, beta_o_q)
    ref_pred = ref_pred.astype(np.uint8)
    tcount = np.zeros((nv, T), dtype=np.uint16)
    chan_flat = []
    for s in range(nv):
        for t in range(T):
            active = np.nonzero(Xv[s, t])[0]
            tcount[s, t] = len(active)
            chan_flat.extend(int(c) for c in active)
    chan_flat = np.array(chan_flat, dtype=np.uint8)

    parts = []
    parts.append("// AUTO-GENERATED by hardware/export_snn_int8.py -- do not edit.\n")
    parts.append("// Fixed-point INT8 LIF SNN (Q16 state) + SHD verification set.\n")
    parts.append("// Shared by snn8_dut (dense) and snn_event_dut (event-driven) sketches.\n")
    parts.append("// Portable across ESP32-S3 and Raspberry Pi Pico (integer-only datapath).\n")
    parts.append(f"// fp32 acc {fp32_acc*100:.2f}%  ->  int8 acc {int8_acc*100:.2f}%\n")
    parts.append("#pragma once\n#include <stdint.h>\n\n")
    parts.append(f"#define N_CH {N_CH}\n#define N_HIDDEN {N_HIDDEN}\n")
    parts.append(f"#define N_CLASSES {N_CLASSES}\n#define T_STEPS {T}\n")
    parts.append(f"#define NV {nv}\n")
    parts.append(f"#define QBITS {Q}\n")
    parts.append(f"#define Q_ONE {ONE}       // real 1.0 == LIF threshold in Q16\n")
    parts.append(f"#define Q_HALF {HALF}     // round-half-up constant\n")
    parts.append(f"#define BETA_H_Q {beta_h_q}\n#define BETA_O_Q {beta_o_q}\n\n")
    parts.append(c_i8_2d("W1Q", W1q) + "\n\n")       # [N_CH][N_HIDDEN]
    parts.append(c_i8_2d("W2Q", W2q) + "\n\n")       # [N_HIDDEN][N_CLASSES]
    parts.append(c_i32_1d("W1SCALE_Q", w1s_q) + "\n")
    parts.append(c_i32_1d("W2SCALE_Q", w2s_q) + "\n\n")
    parts.append(c_u8_1d("VS_LABEL", yv.astype(np.uint8)) + "\n\n")
    parts.append(c_u8_1d("VS_REF_PRED", ref_pred) + "\n\n")
    parts.append("// per-sample, per-timestep active-channel counts [NV*T_STEPS]\n")
    parts.append(c_u16_1d("VS_TCOUNT", tcount.reshape(-1)) + "\n\n")
    parts.append(f"// flat active channel indices, (sample,timestep) order [{len(chan_flat)}]\n")
    parts.append(c_u8_1d("VS_CHAN", chan_flat) + "\n")
    header = "".join(parts)

    for out in OUTS:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as f:
            f.write(header)

    print(f"\n[export] {'  +  '.join(os.path.relpath(o) for o in OUTS)}")
    print(f"  int8 weights: {(W1q.size + W2q.size)/1024:.1f} KB "
          f"(fp32 would be {(W1q.size + W2q.size)*4/1024:.1f} KB)")
    print(f"  BETA_H_Q={beta_h_q} BETA_O_Q={beta_o_q}  Q_ONE={ONE}")
    print(f"  verification samples: {nv}   embedded input events: {len(chan_flat)}")
    print(f"  fidelity target: device preds must equal VS_REF_PRED (int8 reference)")

    # accuracy sidecar for measure_serial.py. Holds BOTH numbers so the harness can
    # label each DUT correctly: the float32 SNN board reports fp32_acc (it reproduces
    # the certified fp32 reference); the int8 and event-driven boards report int8_acc
    # (the event kernel is bit-exact to the dense int8 kernel -- verify_snn_event.py).
    accj = os.path.join(RESULTS, "snn_int8.json")
    with open(accj, "w") as f:
        json.dump(dict(model="snn", int8_acc=float(int8_acc), fp32_acc=float(fp32_acc),
                       n_test=int(len(yte))), f, indent=2)
    print(f"  [acc] {os.path.relpath(accj)}: int8 {int8_acc*100:.2f}%  fp32 {fp32_acc*100:.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
