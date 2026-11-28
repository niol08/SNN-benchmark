"""
The naive Brian2 port, kept to measure the pitfall reported in the paper.

Input is delivered the obvious way, through a SpikeGeneratorGroup and Synapses.
Under Brian2's default schedule (integrate -> threshold -> synapses -> reset) the
input arrives after the threshold test and is leaked before it can cause a spike.
run_brian2.py is the corrected port.

Run under the BRIAN2 venv:  venv-brian2/bin/python src/naive_brian2.py
Writes only results/brian2_naive.json.
"""
import json
import os

import numpy as np
from brian2 import (
    Network, NeuronGroup, SpikeGeneratorGroup, SpikeMonitor, StateMonitor,
    Synapses, defaultclock, prefs, second,
)

from lif_spec import (
    DT, N_CH, N_CLASSES, N_HIDDEN, T, TAU_MEM, TAU_OUT, THRESHOLD,
    forward_reference,
)

prefs.codegen.target = "numpy"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "shd_prepared.npz")
RESULTS = os.path.join(HERE, "..", "results")


def main():
    defaultclock.dt = DT * second
    w = np.load(os.path.join(RESULTS, "weights.npz"))
    W1, W2 = w["W1"].astype(float), w["W2"].astype(float)
    d = np.load(DATA)
    X, y = d["X_test"].astype(np.float32), d["y_test"]
    ref = forward_reference(X, w["W1"], w["W2"])[0].argmax(1)

    inp = SpikeGeneratorGroup(N_CH, [0], [0] * second)
    G = NeuronGroup(N_HIDDEN, "dv/dt = -v/tau : 1", threshold="v>=thr",
                    reset="v=0", method="exact",
                    namespace={"tau": TAU_MEM * second, "thr": THRESHOLD})
    O = NeuronGroup(N_CLASSES, "dv/dt = -v/tau : 1", method="exact",
                    namespace={"tau": TAU_OUT * second})
    S1 = Synapses(inp, G, "w:1", on_pre="v_post += w")
    S1.connect()
    S1.w = W1[S1.i[:], S1.j[:]]
    S2 = Synapses(G, O, "w:1", on_pre="v_post += w")
    S2.connect()
    S2.w = W2[S2.i[:], S2.j[:]]
    spikes = SpikeMonitor(G, record=False)
    out = StateMonitor(O, "v", record=True, when="end")
    net = Network(inp, G, O, S1, S2, spikes, out)
    net.store()

    pred = np.zeros(len(X), dtype=np.int64)
    count = np.zeros(len(X))
    for k, x in enumerate(X):
        net.restore()
        t, c = np.nonzero(x)
        inp.set_spikes(c, (t * DT) * second)
        net.run(T * DT * second)
        pred[k] = out.v[:].max(axis=1).argmax()
        count[k] = int(spikes.num_spikes)
        if (k + 1) % 500 == 0:
            print(f"  {k+1}/{len(X)}", flush=True)

    res = dict(n=len(X), ref_agreement=float((pred == ref).mean()),
               accuracy=float((pred == y).mean()),
               avg_spikes=float(count.mean()))
    with open(os.path.join(RESULTS, "brian2_naive.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(res)


if __name__ == "__main__":
    main()
