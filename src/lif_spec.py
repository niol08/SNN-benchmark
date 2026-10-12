"""
Single source of truth for the shared spiking model — deliberately torch-free
so every substrate can import it: the PyTorch trainer (main venv), the Nengo
replay (main venv) AND the Brian2 replay (separate numpy<2 venv).

The model is a feed-forward current-based LIF network, discretised at a fixed
timestep DT (equal to the SHD bin width). One hidden spiking layer, one
non-spiking leaky-integrator output layer read out by max-over-time. Exactly
this update is what train_snn.py learns, what run_brian2.py / run_nengo.py
replay, and what the hardware port will execute:

    per timestep t, for a sample with input spikes x[t] in {0,1}^C
        # hidden LIF (spiking, reset-to-zero)
        U   <- beta_h * U + x[t] @ W1
        S    = 1[U >= THRESHOLD]
        U   <- U * (1 - S)                     # reset spiked neurons to 0
        # output leaky integrator (non-spiking)
        Vout <- beta_o * Vout + S @ W2
        out_max = max(out_max, Vout)           # readout accumulator
    logits = out_max ;  prediction = argmax(logits)

`forward_reference` below is the ground-truth numpy implementation. Because it
depends only on (W1, W2, x) and the constants here, running it must give the
SAME spikes as the trained torch net and as the Brian2 / Nengo simulations;
that identity is how we certify the comparison is apples-to-apples.
"""
import math

import numpy as np

# ----------------------------- model constants -------------------------------
DT = 0.010          # s, simulation timestep == SHD bin width (10 ms)
TAU_MEM = 0.020     # s, hidden membrane time constant  -> beta_h = exp(-DT/TAU_MEM)
TAU_OUT = 0.100     # s, output integrator time constant -> beta_o (slow, accumulates)
THRESHOLD = 1.0     # hidden spike threshold
N_CH = 70           # input channels (SHD 700 grouped by 10)
N_HIDDEN = 128
N_CLASSES = 20
T = 100             # timesteps per sample (SHD binned to 100 x 10 ms)


def beta_hidden() -> float:
    return math.exp(-DT / TAU_MEM)


def beta_out() -> float:
    return math.exp(-DT / TAU_OUT)


# metadata bundle persisted alongside trained weights so every substrate agrees
CONFIG = dict(
    DT=DT, TAU_MEM=TAU_MEM, TAU_OUT=TAU_OUT, THRESHOLD=THRESHOLD,
    N_CH=N_CH, N_HIDDEN=N_HIDDEN, N_CLASSES=N_CLASSES, T=T,
    beta_hidden=beta_hidden(), beta_out=beta_out(),
)


def forward_reference(X, W1, W2, record=False):
    """Ground-truth numpy forward pass, batched.

    X  : (B, T, C) float, binary spikes
    W1 : (C, H)    float
    W2 : (H, K)    float
    Returns
        logits : (B, K)  = max-over-time of output membrane
        spikes : (B, T, H) hidden spikes if record else None
    All math in float32 to mirror the torch net for exact spike comparison.
    """
    X = np.asarray(X, dtype=np.float32)
    W1 = np.asarray(W1, dtype=np.float32)
    W2 = np.asarray(W2, dtype=np.float32)
    B, T_, C_ = X.shape
    H = W1.shape[1]
    K = W2.shape[1]
    beta_h = np.float32(beta_hidden())
    beta_o = np.float32(beta_out())
    thr = np.float32(THRESHOLD)

    U = np.zeros((B, H), dtype=np.float32)
    Vout = np.zeros((B, K), dtype=np.float32)
    out_max = np.full((B, K), -np.inf, dtype=np.float32)
    spikes = np.zeros((B, T_, H), dtype=np.float32) if record else None

    for t in range(T_):
        U = beta_h * U + X[:, t, :] @ W1
        S = (U >= thr).astype(np.float32)
        U = U * (np.float32(1.0) - S)
        Vout = beta_o * Vout + S @ W2
        out_max = np.maximum(out_max, Vout)
        if record:
            spikes[:, t, :] = S

    return out_max, spikes


def forward_reference_traced(X, W1, W2, dtype=np.float32):
    """Ground-truth forward pass that records EVERYTHING, for fidelity auditing.

    Identical arithmetic to `forward_reference`, but returns the full hidden
    spike raster and the full output-membrane trace, and lets the caller pick
    the working precision (float32 vs float64) so numeric-format sensitivity can
    be quantified.

    X  : (B, T, C) float, binary spikes
    W1 : (C, H) ;  W2 : (H, K)
    Returns
        out_max : (B, K)      max-over-time output membrane (the logits)
        spikes  : (B, T, H)   hidden spike raster (0/1)
        vout    : (B, T, K)   output-integrator membrane after each step
    """
    dt = np.dtype(dtype)
    X = np.asarray(X, dtype=dt)
    W1 = np.asarray(W1, dtype=dt)
    W2 = np.asarray(W2, dtype=dt)
    B, T_, C_ = X.shape
    H = W1.shape[1]
    K = W2.shape[1]
    beta_h = dt.type(beta_hidden())
    beta_o = dt.type(beta_out())
    thr = dt.type(THRESHOLD)

    U = np.zeros((B, H), dtype=dt)
    Vout = np.zeros((B, K), dtype=dt)
    out_max = np.full((B, K), -np.inf, dtype=dt)
    spikes = np.zeros((B, T_, H), dtype=dt)
    vout = np.zeros((B, T_, K), dtype=dt)

    for t in range(T_):
        U = beta_h * U + X[:, t, :] @ W1
        S = (U >= thr).astype(dt)
        U = U * (dt.type(1.0) - S)
        Vout = beta_o * Vout + S @ W2
        out_max = np.maximum(out_max, Vout)
        spikes[:, t, :] = S
        vout[:, t, :] = Vout

    return out_max, spikes, vout


def synops_from_spikes(X, spikes, W1_nnz_per_in=None):
    """Synaptic-operation count per sample (SNN energy proxy).

    A synaptic op happens whenever a spike is routed across a synapse. For a
    dense fan-out: input layer contributes (#input spikes) * H, hidden layer
    contributes (#hidden spikes) * K.
        X      : (B, T, C) binary input spikes
        spikes : (B, T, H) hidden spikes
    Returns synops : (B,) float
    """
    in_spikes = np.asarray(X).reshape(len(X), -1).sum(1)      # per sample
    hid_spikes = np.asarray(spikes).reshape(len(spikes), -1).sum(1)
    return in_spikes * N_HIDDEN + hid_spikes * N_CLASSES
