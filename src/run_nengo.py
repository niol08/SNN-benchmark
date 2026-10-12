"""
Replay the trained shared SNN (results/weights.npz) inside the Nengo simulator.

To make this a genuine same-model comparison rather than an NEF-optimised
network, we do NOT use Nengo's default encoders/decoders. Instead we define
custom neuron types that implement exactly the lif_spec update and connect
populations neuron-to-neuron with the trained weight matrices (synapse=None,
gain=1, bias=0). Nengo is thus used purely as the simulation engine.

The simulator is built ONCE; each sample is run via sim.reset()+sim.run() so the
measured per-sample latency excludes graph construction. We validate by checking
prediction agreement against lif_spec.forward_reference (the certified ground
truth); Nengo's one-step connection pipeline can shift individual spikes, so we
report prediction agreement and spike-count ratio rather than bit-exact spikes.

Run under the MAIN venv:  venv/bin/python src/run_nengo.py [--limit N]
"""
import argparse
import os
import time

import numpy as np
import nengo

from lif_spec import (
    DT, N_CH, N_HIDDEN, N_CLASSES, T, THRESHOLD,
    beta_hidden, beta_out, forward_reference, synops_from_spikes,
)

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data", "shd_prepared.npz")
RESULTS = os.path.join(HERE, "..", "results")


class DiscreteLIF(nengo.neurons.NeuronType):
    """Spiking: v <- beta*v + J ; spike if v>=thr ; reset v=0. Output is 0/1."""
    state = {"voltage": nengo.dists.Uniform(0, 0)}
    spiking = True

    def __init__(self, beta, threshold=THRESHOLD):
        super().__init__()
        self.beta = beta
        self.threshold = threshold

    def gain_bias(self, max_rates, intercepts):
        n = len(max_rates)
        return np.ones(n), np.zeros(n)

    def max_rates_intercepts(self, gain, bias):   # NEF bookkeeping only; unused
        n = len(gain)
        return np.ones(n), np.zeros(n)

    def rates(self, x, gain, bias):               # only used by NEF solvers; unused here
        return np.zeros((np.atleast_2d(x).shape[0], len(gain)))

    def step(self, dt, J, output, voltage):
        voltage[...] = self.beta * voltage + J
        spiked = voltage >= self.threshold
        output[...] = spiked                # 0/1 (not scaled by 1/dt)
        voltage[spiked] = 0.0


class LeakyIntegrator(nengo.neurons.NeuronType):
    """Non-spiking readout: v <- beta*v + J ; output = v (never resets)."""
    state = {"voltage": nengo.dists.Uniform(0, 0)}
    spiking = False

    def __init__(self, beta):
        super().__init__()
        self.beta = beta

    def gain_bias(self, max_rates, intercepts):
        n = len(max_rates)
        return np.ones(n), np.zeros(n)

    def max_rates_intercepts(self, gain, bias):   # NEF bookkeeping only; unused
        n = len(gain)
        return np.ones(n), np.zeros(n)

    def rates(self, x, gain, bias):
        return np.zeros((np.atleast_2d(x).shape[0], len(gain)))

    def step(self, dt, J, output, voltage):
        voltage[...] = self.beta * voltage + J
        output[...] = voltage


def build(W1, W2):
    """Build the network once. Returns (sim, holder, out_probe, spk_probe)."""
    holder = {"x": np.zeros((T, N_CH), dtype=np.float32)}

    def feed(t):
        k = int(round(t / DT)) - 1        # Nengo calls node at t=dt,2dt,...
        k = min(max(k, 0), T - 1)
        return holder["x"][k]

    net = nengo.Network(seed=0)
    with net:
        inp = nengo.Node(feed, size_out=N_CH)
        hidden = nengo.Ensemble(
            N_HIDDEN, dimensions=1, neuron_type=DiscreteLIF(beta_hidden()),
            gain=np.ones(N_HIDDEN), bias=np.zeros(N_HIDDEN))
        out = nengo.Ensemble(
            N_CLASSES, dimensions=1, neuron_type=LeakyIntegrator(beta_out()),
            gain=np.ones(N_CLASSES), bias=np.zeros(N_CLASSES))
        nengo.Connection(inp, hidden.neurons, transform=W1.T, synapse=None)
        nengo.Connection(hidden.neurons, out.neurons, transform=W2.T, synapse=None)
        spk_probe = nengo.Probe(hidden.neurons)
        out_probe = nengo.Probe(out.neurons)

    sim = nengo.Simulator(net, dt=DT, progress_bar=False)
    return sim, holder, out_probe, spk_probe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="cap test samples")
    ap.add_argument("--dump-traces", type=int, default=0, metavar="N",
                    help="also save the hidden spike raster + output membrane "
                         "trace for the first N samples to nengo_traces.npz "
                         "(for the fidelity audit, src/fidelity.py)")
    args = ap.parse_args()

    w = np.load(os.path.join(RESULTS, "weights.npz"))
    W1, W2 = w["W1"], w["W2"]
    d = np.load(DATA)
    Xte = d["X_test"].astype(np.float32)
    yte = d["y_test"]
    if args.limit:
        Xte, yte = Xte[:args.limit], yte[:args.limit]

    sim, holder, out_probe, spk_probe = build(W1, W2)

    preds = np.zeros(len(Xte), dtype=np.int64)
    spikes_per = np.zeros(len(Xte))
    hidden_spikes = np.zeros((len(Xte), T, N_HIDDEN), dtype=np.float32)
    ndump = min(args.dump_traces, len(Xte))
    out_traces = np.zeros((ndump, T, N_CLASSES), dtype=np.float32) if ndump else None
    t0 = time.perf_counter()
    for i, x in enumerate(Xte):
        holder["x"] = x
        sim.reset()
        sim.run(T * DT, progress_bar=False)
        out_trace = sim.data[out_probe]          # (T, K) = membrane over time
        preds[i] = out_trace.max(axis=0).argmax()
        sp = sim.data[spk_probe]                 # (T, H) 0/1
        hidden_spikes[i] = sp
        spikes_per[i] = sp.sum()
        if i < ndump:
            out_traces[i] = out_trace
    latency_ms = (time.perf_counter() - t0) / len(Xte) * 1000
    sim.close()

    acc = float((preds == yte).mean())
    avg_spikes = float(spikes_per.mean())
    synops = synops_from_spikes(Xte, hidden_spikes)
    avg_synops = float(synops.mean())

    # validate against certified numpy reference
    r_logits, _ = forward_reference(Xte, W1, W2, record=False)
    ref_pred = r_logits.argmax(1)
    pred_agree = float((preds == ref_pred).mean())

    print(f"Nengo SNN test accuracy: {acc*100:.1f}%")
    print(f"Nengo SNN per-sample latency (sim only): {latency_ms:.3f} ms")
    print(f"Nengo SNN avg spikes/inference: {avg_spikes:.1f}   avg synops: {avg_synops:.0f}")
    print(f"[check] prediction agreement vs numpy reference: {pred_agree*100:.1f}%")

    np.savez(os.path.join(RESULTS, "nengo_results.npz"),
             substrate="SNN - Nengo", acc=acc, latency_ms=latency_ms,
             avg_spikes=avg_spikes, avg_synops=avg_synops, ref_agreement=pred_agree)
    print("[save] results/nengo_results.npz")

    if ndump:
        np.savez(os.path.join(RESULTS, "nengo_traces.npz"),
                 spikes=hidden_spikes[:ndump].astype(np.uint8),
                 vout=out_traces, n=ndump)
        print(f"[save] results/nengo_traces.npz  ({ndump} samples)")


if __name__ == "__main__":
    main()
