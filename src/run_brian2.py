"""
Replay the trained shared SNN (results/weights.npz) inside the Brian2 simulator.

Fidelity note (the crux of a fair cross-substrate comparison):
The reference update (lif_spec) adds each step's input to the membrane BEFORE the
threshold test:  U <- beta*U + x@W1 ; spike if U>=thr.  Brian2's per-step schedule
is  groups(integrate) -> thresholds -> synapses(deliver spikes) -> resets, so an
input delivered through a SpikeGeneratorGroup + Synapses arrives AFTER the
threshold test and is leaked by beta before it can trigger a spike. With our
strong per-step leak (beta_hidden ~ 0.61) that cuts the mean hidden spike count from
706 to 249 and changes about a third of the predictions (src/naive_brian2.py).

We therefore inject the input as a membrane current integrated within the step.
The hidden equation  dv/dt = (-v + stim(t,i))/tau_mem  integrated exactly over dt
gives  v <- beta*v + stim*(1-beta);  feeding stim[k] = (x[k]@W1)/(1-beta) makes
v <- beta*v + x[k]@W1 during the 'groups' phase, i.e. before 'thresholds' -- an
exact match to the reference. The hidden->output path stays a real Brian2 synapse
(on_pre v+=w): its post-threshold delivery is exactly what the leaky output
integrator wants (leak this step, then add this step's hidden spikes).

stim is a (T, N_HIDDEN) TimedArray updated in place per sample; the network and
monitors are built once and store()/restore() reset state between samples, so the
timed region is the run() call only.

Run under the BRIAN2 venv:  venv-brian2/bin/python src/run_brian2.py [--limit N]
"""
import argparse
import os
import time

import numpy as np
from brian2 import (
    NeuronGroup, Synapses, SpikeMonitor, StateMonitor, TimedArray,
    Network, prefs, defaultclock, second,
)

from lif_spec import (
    DT, TAU_MEM, TAU_OUT, THRESHOLD, N_CH, N_HIDDEN, N_CLASSES, T,
    beta_hidden, forward_reference,
)

prefs.codegen.target = "numpy"     # no C++ toolchain dependency

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data", "shd_prepared.npz")
RESULTS = os.path.join(HERE, "..", "results")


def build(W2, record_raster=False):
    defaultclock.dt = DT * second
    tau_mem = TAU_MEM * second
    tau_out = TAU_OUT * second
    thr = THRESHOLD

    # per-sample input current, updated in place (see module docstring)
    stim = TimedArray(np.zeros((T, N_HIDDEN)), dt=DT * second)

    G = NeuronGroup(
        N_HIDDEN, "dv/dt = (-v + stim(t,i))/tau_mem : 1",
        threshold="v>=thr", reset="v=0", method="exact",
        namespace={"tau_mem": tau_mem, "thr": thr, "stim": stim})
    O = NeuronGroup(
        N_CLASSES, "dv/dt = -v/tau_out : 1", method="exact",
        namespace={"tau_out": tau_out})

    S_hid = Synapses(G, O, "w:1", on_pre="v_post += w")
    S_hid.connect()                      # full H x K
    S_hid.w = W2[S_hid.i[:], S_hid.j[:]]

    # record=False counts spikes only (fast); record=True keeps (i, t) so the
    # per-(step, neuron) raster can be reconstructed for the fidelity audit.
    spk = SpikeMonitor(G, record=record_raster)
    outmon = StateMonitor(O, "v", record=True, when="end")  # v after each full step
    net = Network(G, O, S_hid, spk, outmon)
    net.store("init")
    return net, stim, spk, outmon


def _raster_from_monitor(spk):
    """Reconstruct a (T, H) 0/1 raster from a record=True SpikeMonitor.

    Brian2 timestamps a spike with the clock time of the step in which the
    threshold was crossed; step index = round(t / dt). The reference records the
    same step index, so no offset is expected -- but fidelity.py still checks a
    +/-1 step shift and reports it, rather than assuming alignment here.
    """
    raster = np.zeros((T, N_HIDDEN), dtype=np.uint8)
    if len(spk.i) == 0:
        return raster
    steps = np.round(np.asarray(spk.t / defaultclock.dt)).astype(int)
    idx = np.asarray(spk.i)
    m = (steps >= 0) & (steps < T)
    raster[steps[m], idx[m]] = 1
    return raster


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="cap test samples")
    ap.add_argument("--dump-traces", type=int, default=0, metavar="N",
                    help="also save the hidden spike raster + output membrane "
                         "trace for the first N samples to brian2_traces.npz "
                         "(for the fidelity audit, src/fidelity.py)")
    args = ap.parse_args()

    w = np.load(os.path.join(RESULTS, "weights.npz"))
    W1, W2 = w["W1"].astype(float), w["W2"].astype(float)
    d = np.load(DATA)
    Xte = d["X_test"].astype(np.float32)
    yte = d["y_test"]
    if args.limit:
        Xte, yte = Xte[:args.limit], yte[:args.limit]

    ndump = min(args.dump_traces, len(Xte))
    net, stim, spk, outmon = build(W2, record_raster=bool(ndump))
    run_window = T * DT * second
    inv = 1.0 / (1.0 - beta_hidden())      # stim[k] = (x[k]@W1) / (1-beta)

    preds = np.zeros(len(Xte), dtype=np.int64)
    spikes_per = np.zeros(len(Xte))
    synops = np.zeros(len(Xte))
    rasters = np.zeros((ndump, T, N_HIDDEN), dtype=np.uint8) if ndump else None
    vout_tr = np.zeros((ndump, T, N_CLASSES), dtype=np.float32) if ndump else None
    sim_time = 0.0
    for i, x in enumerate(Xte):
        stim.values[:] = (x @ W1) * inv        # (T, H) membrane current
        net.restore("init")
        t0 = time.perf_counter()
        net.run(run_window)
        sim_time += time.perf_counter() - t0
        out_v = outmon.v[:]                     # (K, n_steps)
        preds[i] = out_v.max(axis=1).argmax()
        hid = int(spk.num_spikes)
        spikes_per[i] = hid
        in_spikes = int(x.sum())
        synops[i] = in_spikes * N_HIDDEN + hid * N_CLASSES
        if i < ndump:
            rasters[i] = _raster_from_monitor(spk)
            vout_tr[i] = out_v.T               # (n_steps, K) == (T, K)
    latency_ms = sim_time / len(Xte) * 1000

    acc = float((preds == yte).mean())
    avg_spikes = float(spikes_per.mean())
    avg_synops = float(synops.mean())

    r_logits, r_spikes = forward_reference(Xte, w["W1"], w["W2"], record=True)
    pred_agree = float((preds == r_logits.argmax(1)).mean())
    ref_spikes = float(r_spikes.sum(axis=(1, 2)).mean())

    print(f"Brian2 SNN test accuracy: {acc*100:.1f}%")
    print(f"Brian2 SNN per-sample latency (sim only): {latency_ms:.3f} ms")
    print(f"Brian2 SNN avg spikes/inference: {avg_spikes:.1f}   avg synops: {avg_synops:.0f}")
    print(f"[check] reference avg spikes/inference: {ref_spikes:.1f}")
    print(f"[check] prediction agreement vs numpy reference: {pred_agree*100:.1f}%")

    np.savez(os.path.join(RESULTS, "brian2_results.npz"),
             substrate="SNN - Brian2", acc=acc, latency_ms=latency_ms,
             avg_spikes=avg_spikes, avg_synops=avg_synops, ref_agreement=pred_agree)
    print("[save] results/brian2_results.npz")

    if ndump:
        np.savez(os.path.join(RESULTS, "brian2_traces.npz"),
                 spikes=rasters, vout=vout_tr, n=ndump)
        print(f"[save] results/brian2_traces.npz  ({ndump} samples)")


if __name__ == "__main__":
    main()
