"""Decompose per-sample SNN latency into fixed per-run() overhead vs. the actual
100-step integration, to back the Results-C claim that Brian2's cost is dominated
by per-run() setup rather than the simulation itself.

Method (per substrate, network built ONCE, exactly the timed region each runner
uses):  time run() for a range of step counts n in STEPS, take the median over M
samples, and least-squares fit

        latency(n) = a + b * n

    a     = fixed per-sample overhead that does NOT scale with n
            (per-run() setup, state reset, data marshalling)
    b * T = integration compute for the real T=100-step window

Writes results/latdecomp_<substrate>.npz  with overhead_ms=a, compute_ms=b*T,
r2, and the raw (steps, median_ms) grid so figs/make_figures.py can render it.

Run each substrate in ITS OWN venv (Brian2 lives in the numpy<2 env):
    venv/bin/python        src/bench_latency_decomp.py --substrate nengo
    venv-brian2/bin/python src/bench_latency_decomp.py --substrate brian2
"""
import argparse
import os
import time

import numpy as np

from lif_spec import DT, T, beta_hidden

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "shd_prepared.npz")
RESULTS = os.path.join(HERE, "..", "results")

STEPS = [1, 25, 50, 75, 100]   # step counts to fit the line over
M = 25                          # samples timed per step count (median is used)
WARMUP = 3                      # discard first runs (Brian2 codegen, caches)


def _fit(steps, med_ms):
    """Least-squares latency(n) = a + b*n; return (a, b, r2)."""
    steps = np.asarray(steps, dtype=float)
    med = np.asarray(med_ms, dtype=float)
    A = np.vstack([np.ones_like(steps), steps]).T
    (a, b), *_ = np.linalg.lstsq(A, med, rcond=None)
    pred = A @ np.array([a, b])
    ss_res = float(((med - pred) ** 2).sum())
    ss_tot = float(((med - med.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return float(a), float(b), float(r2)


def bench_brian2(Xte, W1, W2):
    import run_brian2 as rb
    from brian2 import second

    net, stim, spk, outmon = rb.build(W2)
    inv = 1.0 / (1.0 - beta_hidden())
    stim.values[:] = (Xte[0] @ W1) * inv        # fixed input; timing only

    for _ in range(WARMUP):                     # trigger code generation
        net.restore("init"); net.run(T * DT * second)

    med = []
    for n in STEPS:
        window = n * DT * second
        samp = np.empty(M)
        for i in range(M):
            net.restore("init")
            t0 = time.perf_counter()
            net.run(window)
            samp[i] = (time.perf_counter() - t0) * 1000.0
        med.append(float(np.median(samp)))
    return med


def bench_nengo(Xte, W1, W2):
    import run_nengo as rn

    sim, holder, out_probe, spk_probe = rn.build(W1, W2)
    holder["x"] = Xte[0]                          # fixed input; timing only

    for _ in range(WARMUP):
        sim.reset(); sim.run(T * DT, progress_bar=False)

    med = []
    for n in STEPS:
        samp = np.empty(M)
        for i in range(M):
            sim.reset()
            t0 = time.perf_counter()
            sim.run(n * DT, progress_bar=False)
            _ = sim.data[out_probe]               # marshalling is part of latency
            samp[i] = (time.perf_counter() - t0) * 1000.0
        med.append(float(np.median(samp)))
    sim.close()
    return med


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--substrate", required=True, choices=["brian2", "nengo"])
    args = ap.parse_args()

    w = np.load(os.path.join(RESULTS, "weights.npz"))
    W1, W2 = w["W1"].astype(float), w["W2"].astype(float)
    d = np.load(DATA)
    Xte = d["X_test"].astype(np.float32)

    bench = {"brian2": bench_brian2, "nengo": bench_nengo}[args.substrate]
    med = bench(Xte, W1, W2)
    a, b, r2 = _fit(STEPS, med)
    overhead_ms = a
    compute_ms = b * T                            # integration for real T steps

    print(f"[{args.substrate}] per-step medians (ms): "
          + ", ".join(f"{n}:{m:.2f}" for n, m in zip(STEPS, med)))
    print(f"[{args.substrate}] overhead={overhead_ms:.2f} ms  "
          f"compute(T={T})={compute_ms:.2f} ms  total={overhead_ms+compute_ms:.2f} ms  "
          f"R^2={r2:.4f}")

    out = os.path.join(RESULTS, f"latdecomp_{args.substrate}.npz")
    np.savez(out, substrate=args.substrate, overhead_ms=overhead_ms,
             compute_ms=compute_ms, r2=r2,
             steps=np.array(STEPS), median_ms=np.array(med), T=T)
    print(f"[save] {out}")


if __name__ == "__main__":
    main()
