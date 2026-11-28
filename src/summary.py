"""
Combine all substrate result files into one comparison table with a consistent
energy column, and write results/summary.csv + results/summary.md.

Energy per inference is a technology-normalised proxy (see energy.py):
  CNN  -> n_macs  x E_MAC (4.6 pJ)      SNN -> avg_synops x E_AC (0.9 pJ)
Accuracy, latency and spike counts are measured; ref agreement is the fraction
of test predictions that match the certified lif_spec numpy reference (the
same-model fidelity check for the simulator replays).

Run under the MAIN venv:  venv/bin/python src/summary.py
"""
import csv
import glob
import json
import os

import numpy as np

from energy import cnn_energy, cnn_energy_binary_aware, snn_energy
from lif_spec import N_HIDDEN, N_CLASSES, T as SNN_T

HERE = os.path.dirname(__file__)
RESULTS = os.path.join(HERE, "..", "results")

# Per-step neuron ("leak") updates, activity-INDEPENDENT: every hidden and output
# neuron does a leak-multiply (beta*U) + integrate-add -- one MAC-equivalent -- on
# every one of the T steps. Count = (H + K) * T = (128 + 20) * 100 = 14,800. The
# original proxy counted only synops and omitted this term; energy.snn_energy now
# includes it (see its docstring). Sourced from the shared model in lif_spec.py.
SNN_NEURON_UPDATES = (N_HIDDEN + N_CLASSES) * SNN_T

# CNN first conv sees the BINARY {0,1} SHD event tensor: Conv1d(70->32, k=5) over
# T=100 => 100 * 32 * 70 * 5 = 1,120,000 MACs (~61% of the CNN's 1,839,360). On a
# binary operand those multiplies reduce to accumulates, the same concession the
# SNN's binary-spike input layer already gets. Used only for the like-for-like
# sensitivity ratio printed below (NOT the primary CNN energy, which is dense).
CNN_BINARY_INPUT_MACS = 100 * 32 * 70 * 5

# display order; (filename, is_cnn). Measured-hardware results are handled
# separately below (one results/hardware_<device>.npz per profiled board).
FILES = [
    ("cnn_results.npz", True),
    ("snn_pytorch_results.npz", False),
    ("nengo_results.npz", False),
    ("brian2_results.npz", False),
]

BENCH_KEYS = {"cnn_results.npz": "cnn", "snn_pytorch_results.npz": "pytorch",
              "nengo_results.npz": "nengo", "brian2_results.npz": "brian2"}


def load(fname):
    path = os.path.join(RESULTS, fname)
    if not os.path.exists(path):
        return None
    d = np.load(path, allow_pickle=True)
    row = {k: d[k].item() if d[k].shape == () else d[k] for k in d.files}
    if fname in BENCH_KEYS:
        # latency comes from the single-protocol benchmark (src/bench_latency.py),
        # not from the per-substrate file, whose timer did not cover the same work
        with open(os.path.join(RESULTS, "latency_bench.json")) as f:
            row["latency_ms"] = json.load(f)["engines"][BENCH_KEYS[fname]]["latency_ms"]
    return row


def main():
    rows = []
    hw_rows = []
    for fname, is_cnn in FILES:
        d = load(fname)
        if d is None:
            continue
        if is_cnn:
            ops = float(d["n_macs"])
            energy_j = cnn_energy(ops)
            row = dict(substrate=str(d["substrate"]), acc=float(d["acc"]),
                       latency_ms=float(d["latency_ms"]), spikes=None,
                       ops=ops, ops_kind="MAC", energy_uj=energy_j * 1e6,
                       agree=None)
        else:
            ops = float(d["avg_synops"])
            energy_j = snn_energy(ops, SNN_NEURON_UPDATES)
            row = dict(substrate=str(d["substrate"]), acc=float(d["acc"]),
                       latency_ms=float(d["latency_ms"]),
                       spikes=float(d["avg_spikes"]),
                       ops=ops, ops_kind="synop", energy_uj=energy_j * 1e6,
                       agree=float(d["ref_agreement"]) if "ref_agreement" in d else None)
        rows.append(row)

    # measured-hardware rows: one results/hardware_<device>.npz per profiled board,
    # so the ESP32-S3 and Pico 2 both appear (a second board never clobbers the
    # first). Sorted for stable ordering; the legacy single-device file is ignored.
    for path in sorted(glob.glob(os.path.join(RESULTS, "hardware_*.npz"))):
        if os.path.basename(path) == "hardware_results.npz":
            continue  # superseded by per-device files; skip to avoid a stale/dup row
        d = load(os.path.basename(path))
        if d is not None and "energy_uj" in d:
            hw_rows.append(d)

    if not rows:
        print("no result files found in results/")
        return

    # energy efficiency vs CNN baseline
    cnn_e = next((r["energy_uj"] for r in rows if r["ops_kind"] == "MAC"), None)

    # ---- corrected-proxy transparency (drives the paper's Table & IV-E prose) ----
    from energy import E_MAC, E_AC
    snn_syn = next((r["ops"] for r in rows if r["ops_kind"] == "synop"), None)
    cnn_macs = next((r["ops"] for r in rows if r["ops_kind"] == "MAC"), None)
    if snn_syn is not None and cnn_macs is not None:
        syn_uj = snn_syn * E_AC * 1e6
        leak_uj = SNN_NEURON_UPDATES * E_MAC * 1e6
        snn_uj = syn_uj + leak_uj                         # corrected SNN proxy
        cnn_dense_uj = cnn_macs * E_MAC * 1e6             # CNN as dense (primary)
        cnn_bin_uj = cnn_energy_binary_aware(cnn_macs, CNN_BINARY_INPUT_MACS) * 1e6
        print("\nCorrected per-operation proxy (leak/neuron-updates now included):")
        print(f"  SNN  = {syn_uj:.3f} synop + {leak_uj:.3f} leak "
              f"= {snn_uj:.3f} uJ   (was {syn_uj:.3f} uJ, synops only)")
        print(f"  CNN dense              = {cnn_dense_uj:.3f} uJ  ->  "
              f"ratio {cnn_dense_uj / snn_uj:.1f}x  (primary headline)")
        print(f"  CNN binary-input-aware = {cnn_bin_uj:.3f} uJ  ->  "
              f"ratio {cnn_bin_uj / snn_uj:.1f}x  "
              f"(sensitivity: conv1 {CNN_BINARY_INPUT_MACS:,} MACs as ACs, "
              f"{100 * CNN_BINARY_INPUT_MACS / cnn_macs:.0f}% of CNN)")

    # ---- console table ----
    hdr = f"{'Substrate':<26}{'Acc %':>7}{'Lat ms':>9}{'Spikes':>9}{'Ops/inf':>12}{'Energy µJ':>12}{'xCNN':>8}{'Ref %':>8}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        sp = f"{r['spikes']:.0f}" if r["spikes"] is not None else "-"
        eff = f"{cnn_e / r['energy_uj']:.1f}" if cnn_e else "-"
        ag = f"{r['agree']*100:.1f}" if r["agree"] is not None else "-"
        print(f"{r['substrate']:<26}{r['acc']*100:>7.1f}{r['latency_ms']:>9.2f}"
              f"{sp:>9}{r['ops']:>12,.0f}{r['energy_uj']:>12.3f}{eff:>8}{ag:>8}")

    # ---- CSV ----
    csv_path = os.path.join(RESULTS, "summary.csv")
    with open(csv_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["substrate", "accuracy", "latency_ms", "avg_spikes",
                     "ops_per_inf", "ops_kind", "energy_uj", "energy_x_vs_cnn",
                     "ref_agreement"])
        for r in rows:
            eff = cnn_e / r["energy_uj"] if cnn_e else ""
            wr.writerow([r["substrate"], f"{r['acc']:.4f}", f"{r['latency_ms']:.4f}",
                         "" if r["spikes"] is None else f"{r['spikes']:.1f}",
                         f"{r['ops']:.0f}", r["ops_kind"], f"{r['energy_uj']:.4f}",
                         f"{eff:.2f}" if eff != "" else "",
                         "" if r["agree"] is None else f"{r['agree']:.4f}"])

    # ---- Markdown (for the paper draft) ----
    md_path = os.path.join(RESULTS, "summary.md")
    with open(md_path, "w") as f:
        f.write("| Substrate | Acc (%) | Latency (ms) | Spikes/inf | Ops/inf | "
                "Energy/inf (µJ) | vs CNN | Ref agree (%) |\n")
        f.write("|---|--:|--:|--:|--:|--:|--:|--:|\n")
        for r in rows:
            sp = f"{r['spikes']:.0f}" if r["spikes"] is not None else "—"
            eff = f"{cnn_e / r['energy_uj']:.1f}×" if cnn_e else "—"
            ag = f"{r['agree']*100:.1f}" if r["agree"] is not None else "—"
            f.write(f"| {r['substrate']} | {r['acc']*100:.1f} | {r['latency_ms']:.2f} "
                    f"| {sp} | {r['ops']:,.0f} ({r['ops_kind']}) | {r['energy_uj']:.3f} "
                    f"| {eff} | {ag} |\n")

    # ---- measured-hardware section (real power, reported separately) ----
    if hw_rows:
        def _pm(d, base):                      # "val" or "val ± std" if a std field exists
            v = float(d[base])
            sk = base + "_std"
            if sk in d and float(d[sk]) > 0:
                return f"{v:.2f} ± {float(d[sk]):.2f}"
            return f"{v:.2f}"

        print("\nMeasured hardware (real INA226 power -- NOT the per-op proxy above):")
        hh = f"{'Device':<30}{'Acc %':>7}{'Lat ms':>9}{'Idle mW':>9}{'Act mW':>9}{'Energy µJ':>18}{'Dyn µJ':>16}"
        print(hh)
        print("-" * len(hh))
        with open(md_path, "a") as f:
            f.write("\n**Measured hardware (real INA226 power):**\n\n")
            f.write("| Device | Acc (%) | Latency (ms) | Idle (mW) | Active (mW) | "
                    "Energy/inf (µJ) | Dynamic (µJ) |\n")
            f.write("|---|--:|--:|--:|--:|--:|--:|\n")
            for d in hw_rows:
                e_str, dyn_str = _pm(d, "energy_uj"), _pm(d, "dyn_energy_uj")
                print(f"{str(d['substrate']):<30}{float(d['acc'])*100:>7.1f}"
                      f"{float(d['latency_ms']):>9.3f}{float(d['idle_mW']):>9.1f}"
                      f"{float(d['active_mW']):>9.1f}{e_str:>18}{dyn_str:>16}")
                f.write(f"| {d['substrate']} | {float(d['acc'])*100:.1f} "
                        f"| {float(d['latency_ms']):.3f} | {float(d['idle_mW']):.1f} "
                        f"| {float(d['active_mW']):.1f} | {e_str} "
                        f"| {dyn_str} |\n")

    print(f"\n[save] {os.path.relpath(csv_path)}  and  {os.path.relpath(md_path)}")


if __name__ == "__main__":
    main()
