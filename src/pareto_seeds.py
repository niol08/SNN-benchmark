"""
Multi-seed robustness for the Pareto sweep's *comparative* points (reviewer item 9).

The headline Pareto claim rests on two single-seed comparisons:
  * a parameter-matched NON-spiking MLP (H=128) beats the feed-forward SNN on BOTH
    accuracy and energy, and
  * a recurrent SNN (H=128) recovers ~11 accuracy points over the feed-forward SNN.
A single seed cannot tell whether those orderings are robust to initialisation. This
script retrains the three H=128 models (feed-forward LIF SNN, recurrent LIF SNN,
param-matched rate MLP) across several seeds and reports mean +/- std of accuracy and
the corrected energy proxy, so the ordering can be read off with a spread.

Discipline mirrors variance_seeds.py: the test set and the train/val split are held
fixed (random_state=0); only weight init and mini-batch order vary with the seed. It
reuses the exact model classes and energy accounting of pareto_sweep.py and writes a
SEPARATE file (results/pareto_seeds.npz) -- it never touches weights.npz, pareto.npz,
or any per-substrate row.

Run under the MAIN venv:
    venv/bin/python src/pareto_seeds.py --seeds 0 1 2 3 4 [--epochs 40]
"""
import argparse
import os
import time

import numpy as np
import torch

import pareto_sweep as ps
from energy import E_MAC, E_AC
from lif_spec import N_CH, N_CLASSES

HERE = os.path.dirname(__file__)
RESULTS = os.path.join(HERE, "..", "results")

# H=128 comparative points, exactly as in pareto_sweep.main()'s configs tail.
MODELS = [("ff-snn", ps.FFSNN, 128), ("rec-snn", ps.RecSNN, 128),
          ("rate-mlp", ps.RateMLP, 128)]


def energy_uj(kind, model, H, Xte):
    """Corrected proxy, identical to pareto_sweep.main()."""
    if kind == "rate-mlp":
        macs = N_CH * H + H * N_CLASSES
        return ps.rate_mlp_energy_uj(H), float(macs), "MAC"
    ops = ps.snn_synops(model, Xte)
    return (ops * E_AC + ps.NEURON_UPDATES(H) * E_MAC) * 1e6, float(ops), "synop"


def _stat(name, unit, vals, fmt="{:.3f}"):
    a = np.asarray(vals, dtype=float)
    print(f"    {name:12s} mean={fmt.format(a.mean())}{unit}  "
          f"std={fmt.format(a.std(ddof=1))}{unit}  "
          f"[{fmt.format(a.min())}, {fmt.format(a.max())}]  n={len(a)}")
    return dict(mean=float(a.mean()), std=float(a.std(ddof=1)),
                min=float(a.min()), max=float(a.max()), n=len(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 1)   # speed; metrics are thread-invariant
    data = ps.snn_data()
    Xte = data[4]
    print(f"pareto multi-seed: {len(args.seeds)} seeds x {args.epochs} epochs/model, "
          f"test={len(Xte)}, seeds={args.seeds}")

    out = {"seeds": np.array(args.seeds), "epochs": args.epochs,
           "kinds": np.array([m[0] for m in MODELS])}
    acc_by = {}
    en_by = {}
    for kind, cls, H in MODELS:
        accs, vals, ens, opss = [], [], [], []
        for s in args.seeds:
            t0 = time.perf_counter()
            torch.manual_seed(s)
            model = cls(H, seed=s)
            acc, val = ps.train(model, data, args.epochs, s)
            e_uj, ops, ops_kind = energy_uj(kind, model, H, Xte)
            accs.append(acc); vals.append(val); ens.append(e_uj); opss.append(ops)
            print(f"[{kind:8s} seed {s}] acc={acc*100:5.2f}%  "
                  f"{ops_kind}={ops:>10,.0f}  E={e_uj:.3f} uJ  "
                  f"({time.perf_counter()-t0:.0f}s)")
        print(f"  {kind} summary:")
        acc_by[kind] = _stat("test acc", "%", np.array(accs) * 100, "{:.2f}")
        en_by[kind] = _stat("energy", " uJ", ens, "{:.3f}")
        out[f"{kind}_acc"] = np.array(accs)
        out[f"{kind}_val"] = np.array(vals)
        out[f"{kind}_energy_uj"] = np.array(ens)
        out[f"{kind}_ops"] = np.array(opss, dtype=float)

    # ------- the two orderings the headline rests on, now with spreads -------
    print("\n=== ordering checks (mean +/- std) ===")
    ff_a, mlp_a, rec_a = acc_by["ff-snn"], acc_by["rate-mlp"], acc_by["rec-snn"]
    ff_e, mlp_e = en_by["ff-snn"], en_by["rate-mlp"]
    print(f"  MLP - FF (acc):  {mlp_a['mean']-ff_a['mean']:+.2f} pt "
          f"(MLP {mlp_a['mean']:.2f}+/-{mlp_a['std']:.2f} vs FF {ff_a['mean']:.2f}+/-{ff_a['std']:.2f})")
    print(f"  MLP / FF (energy): {ff_e['mean']/mlp_e['mean']:.2f}x cheaper "
          f"(MLP {mlp_e['mean']:.3f} vs FF {ff_e['mean']:.3f} uJ)")
    print(f"  REC - FF (acc):  {rec_a['mean']-ff_a['mean']:+.2f} pt "
          f"(REC {rec_a['mean']:.2f}+/-{rec_a['std']:.2f} vs FF {ff_a['mean']:.2f}+/-{ff_a['std']:.2f})")

    np.savez(os.path.join(RESULTS, "pareto_seeds.npz"), **out)
    print(f"\n[save] results/pareto_seeds.npz")


if __name__ == "__main__":
    main()
