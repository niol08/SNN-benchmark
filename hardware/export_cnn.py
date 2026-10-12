"""
Export the trained CNN baseline (results/cnn_weights.npz) as an INT8 model to a C
header (hardware/cnn_dut/model_cnn.h) for on-device inference on the ESP32-S3 and
Raspberry Pi Pico DUTs. This is the reviewers' primary hardware ask -- the CNN, and
an int8 variant, running on the SAME boards as the SNN, so the proxy energy story is
checked against measured silicon.

Quantization (post-training, no retraining):
  * symmetric, zero-point 0 (signed int8, range [-127, 127]) -- so no zero-point
    correction terms in the accumulator;
  * per-output-channel int8 weights (each filter/row gets its own scale);
  * per-tensor int8 activations, scales calibrated from a training subset;
  * the input activation is the BINARY {0,1} SHD tensor, so its scale is EXACTLY 1.0
    (input int8 in {0,1}) -- conv1 carries no input-quantization error;
  * integer-only requantization between layers: a per-channel fixed-point multiplier
    (M0 * 2^-shift, TFLite-style) applied to the int32 accumulator in int64, then an
    arithmetic right shift with round-half-up. No float in the datapath -- which is
    the whole point on the RP2040 (no FPU): int8 avoids the soft-float that makes the
    float32 SNN ~9x slower there.

The SAME integer arithmetic is implemented here in numpy (`int8_infer`) and in the
firmware (hardware/cnn_dut/cnn_dut.ino). The device therefore reproduces THIS
reference's predictions bit-for-bit -- that equality is the on-device fidelity gate
(device preds == VS_REF_PRED). We separately report the int8-vs-fp32 accuracy cost.

Run under the MAIN venv:  venv/bin/python hardware/export_cnn.py [--n 30]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(__file__)
RESULTS = os.path.join(HERE, "..", "results")
DATA = os.path.join(HERE, "..", "data", "shd_prepared.npz")
OUT = os.path.join(HERE, "cnn_dut", "model_cnn.h")

QMAX = 127  # symmetric signed int8 range [-127, 127]


# --------------------------------------------------------------------------- #
# fp32 reference (numpy re-implementation of the PyTorch CNN1D forward)        #
# used to (a) validate the numpy ordering matches PyTorch, (b) calibrate scales
# --------------------------------------------------------------------------- #
def relu(x):
    return np.maximum(0.0, x)


def conv1d_f(x, w, b):
    """x (Cin, T) -> (Cout, T); w (Cout, Cin, K), pad=K//2, stride 1 (PyTorch same)."""
    Cin, T = x.shape
    Cout, _, K = w.shape
    pad = K // 2
    xp = np.pad(x, ((0, 0), (pad, pad)))
    y = np.empty((Cout, T), dtype=np.float64)
    for t in range(T):
        win = xp[:, t:t + K]                       # (Cin, K)
        y[:, t] = (w * win[None]).sum(axis=(1, 2)) + b
    return y


def maxpool2(x):
    """(C, T) -> (C, T//2), non-overlapping window 2 (PyTorch MaxPool1d(2))."""
    C, T = x.shape
    T2 = T // 2
    return x[:, :T2 * 2].reshape(C, T2, 2).max(axis=2)


def fp32_forward(x, W):
    a = maxpool2(relu(conv1d_f(x, W["conv1_w"], W["conv1_b"])))   # (32, 50)
    a = maxpool2(relu(conv1d_f(a, W["conv2_w"], W["conv2_b"])))   # (64, 25)
    a = a.reshape(-1)                                             # 1600 (chan-major)
    a = relu(W["fc1_w"] @ a + W["fc1_b"])                         # 128
    return W["fc2_w"] @ a + W["fc2_b"]                            # 20


# --------------------------------------------------------------------------- #
# int8 quantization helpers (bit-identical to the firmware)                    #
# --------------------------------------------------------------------------- #
def quantize_multiplier(m):
    """Real multiplier m (>0) -> (M0 int32 in [2^30, 2^31), shift>=1) with
    m ~= M0 * 2^-shift.  Matches TFLite's QuantizeMultiplier."""
    if m <= 0.0:
        return 0, 0
    q_frac, exp = math.frexp(m)                # m = q_frac * 2^exp, q_frac in [0.5,1)
    M0 = int(round(q_frac * (1 << 31)))
    shift = 31 - exp
    if M0 == (1 << 31):                        # rounded up to 2^31 -> renormalize
        M0 //= 2
        shift -= 1
    assert 0 <= M0 < (1 << 31) and shift >= 1, (M0, shift, m)
    return M0, shift


def quantize_weights_per_channel(w):
    """w (Cout, ...) -> (int8 Wq same shape, float scale[Cout]).  Symmetric."""
    Cout = w.shape[0]
    flat = w.reshape(Cout, -1)
    scale = np.abs(flat).max(axis=1) / QMAX
    scale[scale == 0] = 1.0                    # dead filter guard
    Wq = np.round(flat / scale[:, None]).clip(-QMAX, QMAX).astype(np.int8)
    return Wq.reshape(w.shape), scale


def requant(acc, M0, shift):
    """Per-channel fixed-point requantize: round(acc * M0 / 2^shift), int64 math,
    arithmetic right shift with round-half-up. acc int32/64, M0/shift broadcast."""
    prod = acc.astype(np.int64) * np.asarray(M0, dtype=np.int64)
    half = (np.int64(1) << (np.asarray(shift, dtype=np.int64) - 1))
    return (prod + half) >> np.asarray(shift, dtype=np.int64)


def conv1d_int(x, wq):
    """x (Cin, T) int, wq (Cout, Cin, K) int8 -> (Cout, T) int32 (no bias)."""
    Cin, T = x.shape
    Cout, _, K = wq.shape
    pad = K // 2
    xp = np.pad(x.astype(np.int32), ((0, 0), (pad, pad)))
    w = wq.astype(np.int32)
    y = np.empty((Cout, T), dtype=np.int32)
    for t in range(T):
        win = xp[:, t:t + K]
        y[:, t] = (w * win[None]).sum(axis=(1, 2))
    return y


# --------------------------------------------------------------------------- #
# C emitters                                                                   #
# --------------------------------------------------------------------------- #
def c_i8_2d(name, arr):
    rows, cols = arr.shape
    lines = [f"const int8_t {name}[{rows}][{cols}] = {{"]
    for r in range(rows):
        vals = ",".join(str(int(v)) for v in arr[r])
        lines.append(f"  {{{vals}}},")
    lines.append("};")
    return "\n".join(lines)


def c_i32_1d(name, arr):
    vals = ", ".join(str(int(v)) for v in arr)
    return f"const int32_t {name}[{len(arr)}] = {{{vals}}};"


def c_u8_1d(name, arr):
    vals = ", ".join(str(int(v)) for v in arr)
    return f"const uint8_t {name}[{len(arr)}] = {{{vals}}};"


def c_u16_1d(name, arr):
    vals = ", ".join(str(int(v)) for v in arr)
    return f"const uint16_t {name}[{len(arr)}] = {{{vals}}};"


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30, help="verification samples to embed")
    ap.add_argument("--calib", type=int, default=512, help="calibration samples")
    args = ap.parse_args()

    wpath = os.path.join(RESULTS, "cnn_weights.npz")
    if not os.path.exists(wpath):
        print(f"ERROR: {os.path.relpath(wpath)} not found. Train the CNN first:\n"
              f"  venv/bin/python src/cnn_baseline.py")
        return 1
    z = np.load(wpath)
    W = {k: z[k].astype(np.float64) for k in
         ["conv1_w", "conv1_b", "conv2_w", "conv2_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b"]}
    fp32_acc = float(z["test_acc"])
    C_in, T_in = int(z["c_in"]), int(z["t_in"])

    d = np.load(DATA)
    # (N, T, C) -> (N, C, T), same transpose cnn_baseline.py feeds the model
    Xte = np.transpose(d["X_test"].astype(np.float64), (0, 2, 1))
    yte = d["y_test"]
    Xtr = np.transpose(d["X_train"].astype(np.float64), (0, 2, 1))

    # --- (a) validate numpy fp32 forward matches PyTorch's stored accuracy ------
    pred_fp = np.array([fp32_forward(Xte[i], W).argmax() for i in range(len(Xte))])
    np_fp32_acc = (pred_fp == yte).mean()
    print(f"[check] numpy fp32 forward acc = {np_fp32_acc*100:.2f}%  "
          f"(PyTorch stored {fp32_acc*100:.2f}%)  "
          f"{'OK' if abs(np_fp32_acc - fp32_acc) < 5e-3 else 'MISMATCH!'}")

    # --- calibrate per-tensor activation scales on a training subset -----------
    rng = np.random.default_rng(0)
    cidx = rng.choice(len(Xtr), size=min(args.calib, len(Xtr)), replace=False)
    max1 = max2 = max3 = max4 = 0.0
    for i in cidx:
        x = Xtr[i]
        a1 = maxpool2(relu(conv1d_f(x, W["conv1_w"], W["conv1_b"])))
        a2 = maxpool2(relu(conv1d_f(a1, W["conv2_w"], W["conv2_b"])))
        flat = a2.reshape(-1)
        a3 = relu(W["fc1_w"] @ flat + W["fc1_b"])
        a4 = W["fc2_w"] @ a3 + W["fc2_b"]
        max1 = max(max1, np.abs(a1).max())
        max2 = max(max2, np.abs(a2).max())
        max3 = max(max3, np.abs(a3).max())
        max4 = max(max4, np.abs(a4).max())
    S0 = 1.0                                   # input is binary {0,1} -> EXACT
    S1, S2, S3, S4 = (max1 / QMAX, max2 / QMAX, max3 / QMAX, max4 / QMAX)

    # --- quantize weights (per output channel) + biases + requant multipliers --
    Wq1, sw1 = quantize_weights_per_channel(W["conv1_w"])
    Wq2, sw2 = quantize_weights_per_channel(W["conv2_w"])
    Wqf1, swf1 = quantize_weights_per_channel(W["fc1_w"])
    Wqf2, swf2 = quantize_weights_per_channel(W["fc2_w"])

    b1 = np.round(W["conv1_b"] / (S0 * sw1)).astype(np.int32)
    b2 = np.round(W["conv2_b"] / (S1 * sw2)).astype(np.int32)
    bf1 = np.round(W["fc1_b"] / (S2 * swf1)).astype(np.int32)
    bf2 = np.round(W["fc2_b"] / (S3 * swf2)).astype(np.int32)

    def mults(sin, sw, sout):
        pairs = [quantize_multiplier(sin * s / sout) for s in sw]
        return (np.array([p[0] for p in pairs], dtype=np.int32),
                np.array([p[1] for p in pairs], dtype=np.int32))

    M1, sh1 = mults(S0, sw1, S1)
    M2, sh2 = mults(S1, sw2, S2)
    M3, sh3 = mults(S2, swf1, S3)
    M4, sh4 = mults(S3, swf2, S4)

    # --- integer forward, bit-identical to the firmware ------------------------
    def int8_infer(x01):
        x = x01.astype(np.int32)                                   # {0,1}, S0=1.0
        a = requant(conv1d_int(x, Wq1) + b1[:, None], M1[:, None], sh1[:, None])
        a = maxpool2(np.clip(a, 0, QMAX))                          # ReLU + pool
        a = requant(conv1d_int(a, Wq2) + b2[:, None], M2[:, None], sh2[:, None])
        a = maxpool2(np.clip(a, 0, QMAX))
        flat = a.reshape(-1).astype(np.int32)
        a3 = requant(Wqf1.astype(np.int32) @ flat + bf1, M3, sh3)
        a3 = np.clip(a3, 0, QMAX)
        scores = requant(Wqf2.astype(np.int32) @ a3 + bf2, M4, sh4)
        return scores

    pred_i8 = np.array([int8_infer(Xte[i]).argmax() for i in range(len(Xte))])
    int8_acc = (pred_i8 == yte).mean()
    agree_fp = (pred_i8 == pred_fp).mean()
    print(f"[int8] test acc = {int8_acc*100:.2f}%   "
          f"(fp32 {np_fp32_acc*100:.2f}%,  quantization cost "
          f"{(np_fp32_acc-int8_acc)*100:+.2f} pts,  argmax agreement w/ fp32 "
          f"{agree_fp*100:.1f}%)")

    # --- verification set: embed sparse binary input + int8 reference preds -----
    nv = min(args.n, len(Xte))
    Xv, yv = Xte[:nv], yte[:nv]
    ref_pred = np.array([int8_infer(Xv[i]).argmax() for i in range(nv)], dtype=np.uint8)
    tcount = np.zeros((nv, T_in), dtype=np.uint16)
    chan_flat = []
    for s in range(nv):
        for t in range(T_in):
            active = np.nonzero(Xv[s, :, t])[0]     # active input channels at step t
            tcount[s, t] = len(active)
            chan_flat.extend(int(c) for c in active)
    chan_flat = np.array(chan_flat, dtype=np.uint8)

    # --- emit the header -------------------------------------------------------
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    T1, T2 = T_in // 2, T_in // 4               # lengths after pool1, pool2
    with open(OUT, "w") as f:
        f.write("// AUTO-GENERATED by hardware/export_cnn.py -- do not edit.\n")
        f.write("// INT8 CNN (post-training symmetric quant) + SHD verification set.\n")
        f.write("// Portable across ESP32-S3 and Raspberry Pi Pico (integer-only datapath).\n")
        f.write(f"// fp32 acc {np_fp32_acc*100:.2f}%  ->  int8 acc {int8_acc*100:.2f}%\n")
        f.write("#pragma once\n#include <stdint.h>\n\n")
        f.write(f"#define C_IN {C_in}\n#define T_IN {T_in}\n")
        f.write(f"#define C1 32\n#define C2 64\n#define FC1_OUT 128\n#define N_CLASSES 20\n")
        f.write(f"#define KSZ 5\n#define PAD 2\n")
        f.write(f"#define T1 {T1}   // length after conv1+pool\n")
        f.write(f"#define T2 {T2}   // length after conv2+pool\n")
        f.write(f"#define FC1_IN (C2*T2)\n")
        f.write(f"#define NV {nv}\n")
        f.write(f"#define QMAX {QMAX}\n\n")

        # conv weights flattened to [Cout][Cin*K]
        f.write(c_i8_2d("CONV1_W", Wq1.reshape(Wq1.shape[0], -1)) + "\n\n")
        f.write(c_i8_2d("CONV2_W", Wq2.reshape(Wq2.shape[0], -1)) + "\n\n")
        f.write(c_i8_2d("FC1_W", Wqf1) + "\n\n")
        f.write(c_i8_2d("FC2_W", Wqf2) + "\n\n")

        f.write(c_i32_1d("CONV1_B", b1) + "\n")
        f.write(c_i32_1d("CONV2_B", b2) + "\n")
        f.write(c_i32_1d("FC1_B", bf1) + "\n")
        f.write(c_i32_1d("FC2_B", bf2) + "\n\n")

        for nm, M, sh in [("M1", M1, sh1), ("M2", M2, sh2),
                          ("M3", M3, sh3), ("M4", M4, sh4)]:
            f.write(c_i32_1d(nm + "_M0", M) + "\n")
            f.write(c_i32_1d(nm + "_SH", sh) + "\n")
        f.write("\n")

        f.write(c_u8_1d("VS_LABEL", yv.astype(np.uint8)) + "\n\n")
        f.write(c_u8_1d("VS_REF_PRED", ref_pred) + "\n\n")
        f.write("// per-sample, per-timestep active-channel counts [NV*T_IN]\n")
        f.write(c_u16_1d("VS_TCOUNT", tcount.reshape(-1)) + "\n\n")
        f.write(f"// flat active channel indices, (sample,timestep) order [{len(chan_flat)}]\n")
        f.write(c_u8_1d("VS_CHAN", chan_flat) + "\n")

    i8_weight_bytes = Wq1.size + Wq2.size + Wqf1.size + Wqf2.size
    print(f"\n[export] {os.path.relpath(OUT)}")
    print(f"  int8 weights: {i8_weight_bytes/1024:.0f} KB "
          f"(fp32 would be {i8_weight_bytes*4/1024:.0f} KB)")
    print(f"  verification samples: {nv}   embedded input events: {len(chan_flat)}")
    print(f"  activation scales  S1={S1:.4g} S2={S2:.4g} S3={S3:.4g} S4={S4:.4g}  (S0=1.0 exact)")
    print(f"  fidelity target: device preds must equal VS_REF_PRED (int8 reference)")

    # accuracy sidecar for measure_serial.py: the int8 CNN's accuracy is the number
    # a CNN-int8 DUT achieves (its on-device preds == this int8 reference), so the
    # hardware row must report THIS, not the SNN's accuracy.
    accj = os.path.join(RESULTS, "cnn_int8.json")
    with open(accj, "w") as f:
        json.dump(dict(model="cnn", int8_acc=float(int8_acc), fp32_acc=float(np_fp32_acc),
                       pytorch_acc=float(fp32_acc), n_test=int(len(yte))), f, indent=2)
    print(f"  [acc] {os.path.relpath(accj)}: int8 {int8_acc*100:.2f}%  fp32 {np_fp32_acc*100:.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
