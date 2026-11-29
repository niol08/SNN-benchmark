# SNN benchmark

Code and result files for *"Beyond Silicon, Measured: An Empirical Benchmark of
Spiking Neural Networks for the Next Paradigm in Neuromorphic Systems"* (Eniola
Oladejo). One frozen leaky integrate-and-fire network is run on a NumPy reference,
Brian2, Nengo, an ESP32-S3 and a Raspberry Pi Pico, and compared with a CNN on the
Spiking Heidelberg Digits (SHD) dataset.

## Layout

| Path | Contents |
|---|---|
| `src/` | Training, simulators, fidelity audit, sweeps and benchmarks |
| `results/` | Frozen weights (`weights.npz`, `cnn_weights.npz`) and saved results |
| `figs/make_figures.py` | Builds the result plots (and its own version of the method diagram; the paper's diagram was drawn separately in draw.io) |
| `hardware/` | Firmware, exporters, power meter and measurement script ([guide](hardware/FIRMWARE.md)) |

## Setup

Brian2 needs `numpy<2`, so it has its own environment. We used Python 3.11.

```bash
python3.11 -m venv venv && venv/bin/pip install -r requirements.txt
python3.11 -m venv venv-brian2 && venv-brian2/bin/pip install -r requirements-brian2.txt
venv/bin/python src/prepare_shd.py       # downloads SHD and writes data/shd_prepared.npz
```

## Rebuild result tables and plots from the saved results

This does not include the rig photos, circuit images or the paper's method diagram. The
script writes `figs/fig_method.pdf`, so keep any diagram of your own under another name
or back it up first.

```bash
venv/bin/python src/summary.py           # substrate and hardware tables
venv/bin/python figs/make_figures.py     # figure PDFs, written to figs/
```

## Re-run experiments

These commands **overwrite files in `results/`**; commit or copy the saved ones first.

| Command | Produces |
|---|---|
| `venv/bin/python src/train_snn.py` | SNN weights (replaces the frozen model) |
| `venv/bin/python src/cnn_baseline.py` | CNN baseline and weights |
| `venv/bin/python src/run_nengo.py --dump-traces 256` | Nengo results and traces |
| `venv-brian2/bin/python src/run_brian2.py --dump-traces 256` | Brian2 results and traces |
| `venv-brian2/bin/python src/naive_brian2.py` | The naive Brian2 port reported as a pitfall (`brian2_naive.json`) |
| `venv/bin/python src/fidelity.py` | Spike-level audit (needs both trace files, which are not tracked) |
| `venv/bin/python src/bench_latency.py` | All software latencies (`latency_bench.json`; Linux, uses `taskset`) |
| `venv/bin/python src/bench_latency_decomp.py --substrate nengo` | Step-count fit (use `venv-brian2` for `brian2`) |
| `venv/bin/python src/pareto_sweep.py` | Width sweep, recurrent SNN, non-spiking control, int8 proxy |
| `venv/bin/python src/pareto_seeds.py` | Five-seed comparison |
| `venv/bin/python src/variance_seeds.py` | Seed variance |
| `venv/bin/python src/prepare_shd_graded.py` then `src/ablate_accuracy.py` | Ablations |
| `venv/bin/python src/review_controls.py causal counts speaker widths` | Causal non-spiking control (`causal_control.npz`), split graded-input ablation (`ablation_counts.npz`; run `prepare_shd_graded.py` first), speaker-disjoint checkpoint check (`speaker_val.json`; reads speaker IDs from the raw `shd_train.h5`), five seeds per width (`width_seeds.npz`). About 2 h on a CPU |

Do not pass `--limit` to the simulator runners unless you intend to replace their saved
results with a subset.

## What to expect

* The software latency column comes from `results/latency_bench.json`. The `latency_ms`
  fields in the per-simulator `.npz` files come from older timers that covered
  different work, and are not used.
* Latencies depend on the machine. Ours came from a laptop and varied between rounds.
* The non-spiking control's energy in `pareto.npz` and `pareto_seeds.npz` was updated
  to include the input histogram without retraining.
* Hardware numbers (`results/hardware_*.npz`) need the physical rig to measure again.
  They hold medians, standard deviations and window counts, not each window's reading.

## License

The code is released under the [MIT License](LICENSE).

The Spiking Heidelberg Digits dataset is not covered by that license. It is released
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) at
<https://zenkelab.org/datasets>. The firmware headers `hardware/*/model_*.h` include a
small set of SHD test samples, grouped into 70 channels and binned into 100 binary time
steps, for the on-device prediction check. Those samples remain under CC BY 4.0. If you
use them or the dataset, credit its authors:

> B. Cramer, Y. Stradmann, J. Schemmel, and F. Zenke, "The Heidelberg spiking data sets
> for the systematic evaluation of spiking neural networks," *IEEE Trans. Neural Netw.
> Learn. Syst.*, vol. 33, no. 7, pp. 2744–2757, 2022.
