"""
Spike-level fidelity audit for the shared SNN across substrates.

Both peer reviews noted that certifying cross-substrate agreement on the
*argmax* alone is weak: two simulators could route different spikes yet still
land on the same class. This script upgrades the fidelity certificate from
"same prediction" to "same spikes and same membrane trajectory", and separately
quantifies how much the choice of numeric precision (float32 vs float64) moves
the logits at all.

For the first N test samples (dumped by `run_nengo.py --dump-traces N` and
`run_brian2.py --dump-traces N`) it reports, per substrate, against the certified
numpy reference (`lif_spec.forward_reference_traced`):

  * spike-train agreement   -- fraction of (sample, step, neuron) raster cells
                               that match, the fraction of samples whose raster
                               matches exactly, and the fraction whose total
                               spike count matches exactly;
  * max |Delta V_out|        -- the largest absolute difference in the output
                               integrator's membrane trace, and in the logits
                               (its max-over-time), over every sample/step/class;
  * best +/-1 step shift     -- because a simulator's pipeline can delay a spike
                               by one step (Nengo's connection pipeline does),
                               we also report the agreement under the best small
                               integer time-shift, and which shift it was, rather
                               than silently assuming alignment.

And, reference-only (no substrate needed), the float32-vs-float64 sensitivity:
the max |Delta logits|, whether any prediction flips, and the raster agreement
between the two precisions.

Run under the MAIN venv (needs only numpy):  venv/bin/python src/fidelity.py
Prerequisite dumps:
    venv/bin/python        src/run_nengo.py  --dump-traces 256
    venv-brian2/bin/python src/run_brian2.py --dump-traces 256
"""
import os

import numpy as np

from lif_spec import forward_reference_traced, N_HIDDEN, N_CLASSES, T

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data", "shd_prepared.npz")
RESULTS = os.path.join(HERE, "..", "results")


def shifted_agreement(sub, ref, shift):
    """Element-wise raster agreement when substrate step t is compared to
    reference step t+shift, on the overlapping region only."""
    T_ = ref.shape[1]
    if shift >= 0:
        a, b = sub[:, : T_ - shift], ref[:, shift:]
    else:
        a, b = sub[:, -shift:], ref[:, : T_ + shift]
    return float((a == b).mean())


def audit_substrate(name, path, ref_spk, ref_vout, ref_logits):
    if not os.path.exists(path):
        print(f"  [skip] {name}: no dump at {os.path.relpath(path)}")
        return None
    d = np.load(path)
    sub_spk = d["spikes"].astype(np.uint8)          # (n, T, H)
    sub_vout = d["vout"].astype(np.float64)          # (n, T, K)
    n = min(len(sub_spk), len(ref_spk))
    sub_spk, sub_vout = sub_spk[:n], sub_vout[:n]
    r_spk = ref_spk[:n].astype(np.uint8)
    r_vout = ref_vout[:n]
    r_logits = ref_logits[:n]

    # --- spike-train agreement (raw, shift = 0) ---
    cell_agree = float((sub_spk == r_spk).mean())
    exact_raster = float((sub_spk == r_spk).all(axis=(1, 2)).mean())
    sub_counts = sub_spk.sum(axis=(1, 2))
    ref_counts = r_spk.sum(axis=(1, 2))
    count_match = float((sub_counts == ref_counts).mean())

    # --- best small integer time-shift ---
    shifts = {s: shifted_agreement(sub_spk, r_spk, s) for s in (-1, 0, 1)}
    best_shift = max(shifts, key=shifts.get)
    best_agree = shifts[best_shift]

    # --- membrane / logit error ---
    max_dv = float(np.abs(sub_vout - r_vout).max())
    sub_logits = sub_vout.max(axis=1)                # (n, K)
    max_dlogit = float(np.abs(sub_logits - r_logits).max())
    pred_agree = float((sub_logits.argmax(1) == r_logits.argmax(1)).mean())

    print(f"  {name}  (n={n})")
    print(f"    spike-raster cell agreement (shift 0) : {cell_agree*100:.3f}%")
    print(f"    samples with identical raster (shift 0): {exact_raster*100:.1f}%")
    print(f"    samples with identical spike count     : {count_match*100:.1f}%")
    print(f"    best shift {best_shift:+d} step -> agreement : {best_agree*100:.3f}%")
    print(f"    max |dV_out| (membrane trace)          : {max_dv:.3e}")
    print(f"    max |d logit| (max-over-time)          : {max_dlogit:.3e}")
    print(f"    prediction agreement                   : {pred_agree*100:.1f}%")
    return dict(
        n=n, cell_agree=cell_agree, exact_raster=exact_raster,
        count_match=count_match, best_shift=best_shift, best_agree=best_agree,
        max_dv=max_dv, max_dlogit=max_dlogit, pred_agree=pred_agree,
    )


def main():
    w = np.load(os.path.join(RESULTS, "weights.npz"))
    W1, W2 = w["W1"], w["W2"]
    d = np.load(DATA)
    Xte = d["X_test"].astype(np.float32)

    # how many samples were dumped (match the smaller of the substrate dumps)
    ns = []
    for f in ("nengo_traces.npz", "brian2_traces.npz"):
        p = os.path.join(RESULTS, f)
        if os.path.exists(p):
            ns.append(int(np.load(p)["n"]))
    N = min(ns) if ns else min(256, len(Xte))
    X = Xte[:N]

    # certified reference, both precisions
    out32, spk32, vout32 = forward_reference_traced(X, W1, W2, dtype=np.float32)
    out64, spk64, vout64 = forward_reference_traced(X, W1, W2, dtype=np.float64)

    print(f"Fidelity audit on the first {N} SHD test samples")
    print("=" * 60)

    # --- numeric-format sensitivity (reference vs itself, fp32 vs fp64) ---
    fp_dlogit = float(np.abs(out32.astype(np.float64) - out64).max())
    fp_flips = int((out32.argmax(1) != out64.argmax(1)).sum())
    fp_raster = float((spk32.astype(np.uint8) == spk64.astype(np.uint8)).mean())
    fp_dv = float(np.abs(vout32.astype(np.float64) - vout64).max())
    print("float32 vs float64 (certified reference against itself):")
    print(f"    max |d logit|                 : {fp_dlogit:.3e}")
    print(f"    max |dV_out|                  : {fp_dv:.3e}")
    print(f"    spike-raster cell agreement   : {fp_raster*100:.4f}%")
    print(f"    predictions flipped           : {fp_flips} / {N}")
    print("-" * 60)

    # --- substrate audits against the fp32 reference (their working precision) ---
    ref_logits32 = out32.astype(np.float64)
    results = {}
    print("substrate vs certified reference (float32):")
    for name, f in (("Nengo", "nengo_traces.npz"), ("Brian2", "brian2_traces.npz")):
        r = audit_substrate(name, os.path.join(RESULTS, f),
                            spk32, vout32.astype(np.float64), ref_logits32)
        if r is not None:
            results[name] = r

    np.savez(
        os.path.join(RESULTS, "fidelity.npz"),
        N=N,
        fp_dlogit=fp_dlogit, fp_dv=fp_dv, fp_raster=fp_raster, fp_flips=fp_flips,
        **{f"{k}_{m}": v for k, r in results.items() for m, v in r.items()},
    )
    print("=" * 60)
    print("[save] results/fidelity.npz")


if __name__ == "__main__":
    main()
