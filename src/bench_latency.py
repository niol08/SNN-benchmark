"""
One latency protocol for every software engine (the paper's latency column).

    * one process per engine, pinned to one CPU core, all math libraries
      limited to one thread;
    * the network is built once, then WARMUP untimed inferences;
    * every one of the test samples, one at a time;
    * the timed region is the same for every engine: from the prepared binary
      input array (T x C) to the predicted class. It includes loading the input
      into the engine, resetting state, running all T steps and the readout.
      It excludes network construction and code generation.
    * ROUNDS independent rounds, with the engines interleaved so that slow drift
      in the machine affects them alike. The reported figure is the median over
      rounds of each round's median per-sample time.

Run with the MAIN venv; it starts the Brian2 engines under venv-brian2:

    venv/bin/python src/bench_latency.py

Writes only results/latency_bench.json. No other result file is touched.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data", "shd_prepared.npz")
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(RESULTS, "latency_bench.json")

ENGINES = {                     # name -> venv that runs it
    "cnn": "venv",
    "pytorch": "venv",
    "nengo": "venv",
    "brian2": "venv-brian2",
    "brian2_cython": "venv-brian2",
}
ROUNDS = 3
WARMUP = 10
CORE = 2
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS")


# ----------------------------------------------------------------- engines ----
# Each make_* returns a function: x (T x C float32) -> predicted class.
def make_cnn(X):
    import numpy as np
    import torch
    from cnn_baseline import CNN1D

    torch.set_num_threads(1)
    z = np.load(os.path.join(RESULTS, "cnn_weights.npz"))
    model = CNN1D(X.shape[2], X.shape[1])
    layers = {"conv1": model.features[0], "conv2": model.features[3],
              "fc1": model.classifier[1], "fc2": model.classifier[3]}
    with torch.no_grad():
        for name, layer in layers.items():
            layer.weight.copy_(torch.from_numpy(z[name + "_w"]))
            layer.bias.copy_(torch.from_numpy(z[name + "_b"]))
    model.eval()

    def infer(x):
        with torch.no_grad():
            t = torch.from_numpy(x.T[None].copy())        # (1, C, T)
            return int(model(t).argmax(1))
    return infer


def make_pytorch(X):
    import numpy as np
    import torch
    from model import LIFNet

    torch.set_num_threads(1)
    w = np.load(os.path.join(RESULTS, "weights.npz"))
    model = LIFNet()
    with torch.no_grad():
        model.W1.copy_(torch.from_numpy(w["W1"].astype(np.float32)))
        model.W2.copy_(torch.from_numpy(w["W2"].astype(np.float32)))
    model.eval()

    def infer(x):
        with torch.no_grad():
            logits, _ = model(torch.from_numpy(x[None]))
            return int(logits.argmax(1))
    return infer


def make_nengo(X):
    import numpy as np
    import run_nengo as rn
    from lif_spec import DT, T

    w = np.load(os.path.join(RESULTS, "weights.npz"))
    sim, holder, out_probe, _ = rn.build(w["W1"], w["W2"])

    def infer(x):
        holder["x"] = x
        sim.reset()
        sim.run(T * DT, progress_bar=False)
        return int(sim.data[out_probe].max(axis=0).argmax())
    return infer


def make_brian2(X, target="numpy"):
    import numpy as np
    import run_brian2 as rb
    from brian2 import prefs, second
    from lif_spec import DT, T, beta_hidden

    prefs.codegen.target = target            # run_brian2 sets "numpy" on import
    w = np.load(os.path.join(RESULTS, "weights.npz"))
    W1, W2 = w["W1"].astype(float), w["W2"].astype(float)
    net, stim, _, outmon = rb.build(W2)
    inv = 1.0 / (1.0 - beta_hidden())

    def infer(x):
        stim.values[:] = (x @ W1) * inv
        net.restore("init")
        net.run(T * DT * second)
        return int(outmon.v[:].max(axis=1).argmax())
    return infer


def make_brian2_cython(X):
    return make_brian2(X, target="cython")


# ------------------------------------------------------------------ worker ----
def worker(name, out_path, limit):
    sys.path.insert(0, HERE)
    import numpy as np
    from lif_spec import forward_reference

    d = np.load(DATA)
    X = d["X_test"].astype(np.float32)
    y = d["y_test"]
    if limit:
        X, y = X[:limit], y[:limit]
    infer = globals()["make_" + name](X)
    for i in range(WARMUP):
        infer(X[i % len(X)])

    ms = np.empty(len(X))
    pred = np.empty(len(X), dtype=np.int64)
    for i, x in enumerate(X):
        t0 = time.perf_counter()
        pred[i] = infer(x)
        ms[i] = (time.perf_counter() - t0) * 1000.0

    res = dict(n=len(X), median_ms=float(np.median(ms)), mean_ms=float(ms.mean()),
               p10_ms=float(np.percentile(ms, 10)),
               p90_ms=float(np.percentile(ms, 90)),
               accuracy=float((pred == y).mean()))
    if name != "cnn":                # check the timed code computes the model
        w = np.load(os.path.join(RESULTS, "weights.npz"))
        ref, _ = forward_reference(X, w["W1"], w["W2"])
        res["ref_agreement"] = float((pred == ref.argmax(1)).mean())
    with open(out_path, "w") as f:
        json.dump(res, f)


# ------------------------------------------------------------------ driver ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=list(ENGINES))
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int, default=0, help="smoke test only")
    args = ap.parse_args()
    if args.worker:
        worker(args.worker, args.out, args.limit)
        return

    env = dict(os.environ, **{v: "1" for v in THREAD_VARS})
    rounds = {name: [] for name in ENGINES}
    with tempfile.TemporaryDirectory() as tmp:
        for r in range(ROUNDS):
            for name, venv in ENGINES.items():
                out = os.path.join(tmp, f"{name}_{r}.json")
                cmd = ["taskset", "-c", str(CORE),
                       os.path.join(ROOT, venv, "bin", "python"),
                       os.path.abspath(__file__), "--worker", name, "--out", out]
                if args.limit:
                    cmd += ["--limit", str(args.limit)]
                load = os.getloadavg()[0]
                p = subprocess.run(cmd, env=env, capture_output=True, text=True)
                if p.returncode:
                    print(f"round {r+1} {name}: FAILED\n{p.stderr[-3000:]}", flush=True)
                    continue
                with open(out) as f:
                    res = json.load(f)
                res["loadavg_1min_at_start"] = load
                rounds[name].append(res)
                print(f"round {r+1} {name:<14} median {res['median_ms']:9.3f} ms  "
                      f"mean {res['mean_ms']:9.3f}  acc {res['accuracy']*100:.2f}%  "
                      f"agree {res.get('ref_agreement', float('nan'))*100:.1f}%  "
                      f"load {load:.2f}", flush=True)

    def med(v):
        v = sorted(v)
        return v[len(v) // 2]

    summary = {}
    for name, rs in rounds.items():
        if rs:
            m = [x["median_ms"] for x in rs]
            summary[name] = dict(latency_ms=med(m), round_min_ms=min(m),
                                 round_max_ms=max(m),
                                 mean_ms=med([x["mean_ms"] for x in rs]),
                                 n_rounds=len(rs), rounds=rs)

    cpu = platform.processor()
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
        with open(f"/sys/devices/system/cpu/cpu{CORE}/cpufreq/scaling_governor") as f:
            governor = f.read().strip()
    except (OSError, StopIteration):
        governor = "unknown"

    if args.limit:
        print("smoke test: nothing saved")
        return
    with open(OUT, "w") as f:
        json.dump(dict(protocol=dict(rounds=ROUNDS, warmup=WARMUP, pinned_core=CORE,
                                     threads=1, cpu=cpu, governor=governor),
                       engines=summary), f, indent=1)
    print(f"[save] {OUT}")


if __name__ == "__main__":
    main()
