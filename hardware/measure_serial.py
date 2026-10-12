"""
Host-side harness for the separate-host hardware power rig. Runs in TWO DECOUPLED
steps, because the DUT's USB serial is NOT available during the battery power run:
the ESP32-S3's USB needs VBUS (the cable's 5 V) to enumerate, and we deliberately
keep the DUT off USB during the battery run so it can never back-power the shunt.

The decoupling is sound because fidelity and latency are power-source-independent:
  * fidelity is deterministic float32 arithmetic -- the board computes bit-identical
    results whether the 5 V comes from USB or from the buck;
  * latency is cycles / clock, and the crystal+PLL clock does not scale with supply
    voltage (no DVFS in these sketches). A sagging battery either stays in
    regulation or browns out and resets -- it never runs slower.
So we measure fidelity + latency on the bench over USB, and combine them with a
power-only battery run in which ONLY the supermini talks to the host.

  STEP 1 -- bench  (DUT on a normal USB cable, no battery):
      python hardware/measure_serial.py bench --device esp32s3 --dut-port /dev/ttyACM0
    Reads the DUT boot report:
        DEVICE=<name>
        FIDELITY agree=NN/NV pct=PP.P
        TIMING latency_ms=.. spikes=..
        READY_FOR_POWER
    Requires fidelity == 100% (else the deployed model != reference) and saves
    results/bench_<device>.json.

  STEP 2 -- power  (DUT on the battery through the INA226, DUT USB unplugged; only
                    the supermini is on workstation USB):
      python hardware/measure_serial.py power --device esp32s3 --meter-port /dev/ttyACM0
    Reads the meter stream (one line per completed active window):
        POWER idle_mW=.. active_mW=.. bus_V=.. n_idle=.. n_active=..
    medians several cycles (the first can be dirtied by the boot/fidelity compute,
    so medianing is deliberate), loads results/bench_<device>.json, and writes
    results/hardware_<device>.npz -- same schema as the simulator results, so
    src/summary.py includes it unchanged (it globs hardware_*.npz, one row/board,
    so measuring a second board never clobbers the first).

Energy/inference = median(active_mW) * latency_ms ; dynamic = (active-idle)*latency.

Dependency:  pip install pyserial
"""
import argparse
import json
import os
import re
import statistics
import time

import numpy as np

HERE = os.path.dirname(__file__)
RESULTS = os.path.join(HERE, "..", "results")

# Each DUT variant -> (substrate label for the paper/summary tables, accuracy source).
# The accuracy source is (json_filename, key) written by the exporters, EXCEPT the
# float32 SNN, whose accuracy is the certified fp32 reference. This replaces the old
# bug where every device reported the SNN weights' test_acc regardless of the model.
#   * float32 SNN     -> fp32 reference accuracy (snn_int8.json:fp32_acc)
#   * int8 SNN        -> int8 SNN accuracy       (snn_int8.json:int8_acc)
#   * int8 SNN event  -> SAME int8 accuracy (event kernel is bit-exact; verify_snn_event.py)
#   * int8 CNN        -> int8 CNN accuracy       (cnn_int8.json:int8_acc)
DEVICES = {
    "esp32s3":           ("SNN fp32 - ESP32-S3 (INA226)",              "snn_int8.json", "fp32_acc"),
    "pico2":             ("SNN fp32 - Raspberry Pi Pico (INA226)",     "snn_int8.json", "fp32_acc"),
    "esp32s3_snn8":      ("SNN int8 - ESP32-S3 (INA226)",              "snn_int8.json", "int8_acc"),
    "pico2_snn8":        ("SNN int8 - Raspberry Pi Pico (INA226)",     "snn_int8.json", "int8_acc"),
    "esp32s3_snn_event": ("SNN int8 event - ESP32-S3 (INA226)",        "snn_int8.json", "int8_acc"),
    "pico2_snn_event":   ("SNN int8 event - Raspberry Pi Pico (INA226)", "snn_int8.json", "int8_acc"),
    "esp32s3_cnn":       ("CNN int8 - ESP32-S3 (INA226)",              "cnn_int8.json", "int8_acc"),
    "pico2_cnn":         ("CNN int8 - Raspberry Pi Pico (INA226)",     "cnn_int8.json", "int8_acc"),
}


def device_substrate(device):
    return DEVICES[device][0]


def device_accuracy(device):
    """Resolve the DUT's reference accuracy from the exporter's JSON sidecar. Errors
    loudly rather than silently substituting the wrong model's number."""
    _, jfile, jkey = DEVICES[device]
    path = os.path.join(RESULTS, jfile)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"accuracy sidecar {os.path.relpath(path)} not found for --device {device}. "
            f"Run the matching exporter first "
            f"({'hardware/export_cnn.py' if 'cnn' in jfile else 'hardware/export_snn_int8.py'}).")
    with open(path) as f:
        j = json.load(f)
    if jkey not in j:
        raise KeyError(f"key '{jkey}' missing from {os.path.relpath(path)}")
    return float(j[jkey])


def bench_path(device, override=None):
    return override or os.path.join(RESULTS, f"bench_{device}.json")


def hw_path(device):
    """Per-device power-results file (mirrors bench_<device>.json), so profiling a
    second board never overwrites the first. summary.py globs hardware_*.npz."""
    return os.path.join(RESULTS, f"hardware_{device}.npz")


def read_dut(port, baud, timeout):
    """Read the DUT boot report; return (device, fidelity_pct, latency_ms, spikes)."""
    import serial
    ser = serial.Serial(port, baud, timeout=1.0)
    print(f"[dut] listening on {port} @ {baud} -- reset the DUT now ...")
    device = fidelity = latency = spikes = None
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        line = ser.readline().decode(errors="replace").strip()
        if not line:
            continue
        print("  [dut] " + line)
        if line.startswith("DEVICE="):
            device = line.split("=", 1)[1].strip()
        elif line.startswith("FIDELITY"):
            m = re.search(r"pct=([\d.]+)", line)
            fidelity = float(m.group(1)) if m else None
        elif line.startswith("TIMING"):
            d = dict(re.findall(r"(\w+)=([-\d.]+)", line))
            latency = float(d.get("latency_ms")) if "latency_ms" in d else None
            spikes = float(d.get("spikes")) if "spikes" in d else None
        elif line.startswith("READY_FOR_POWER"):
            break
    ser.close()
    return device, fidelity, latency, spikes


def read_meter(port, baud, cycles, timeout):
    """Collect `cycles` POWER lines from the meter; return the raw per-window
    lists (idles, actives, buses) so the caller can report both a robust point
    estimate (median) and a spread (std) -- the error bars the reviews asked for."""
    import serial
    ser = serial.Serial(port, baud, timeout=1.0)
    print(f"[meter] listening on {port} @ {baud} -- collecting {cycles} cycles ...")
    idles, actives, buses = [], [], []
    t0 = time.perf_counter()
    while len(actives) < cycles and time.perf_counter() - t0 < timeout:
        line = ser.readline().decode(errors="replace").strip()
        if not line:
            continue
        if line.startswith("POWER"):
            d = dict(re.findall(r"(\w+)=([-\d.]+)", line))
            idles.append(float(d["idle_mW"])); actives.append(float(d["active_mW"]))
            buses.append(float(d["bus_V"]))
            print(f"  [meter] cycle {len(actives)}: {line}")
        elif line.startswith("ERROR"):
            print("  [meter] " + line)
    ser.close()
    return idles, actives, buses


def cmd_bench(args):
    """STEP 1: capture fidelity + latency from the DUT over USB (no battery)."""
    device, fidelity, latency_ms, spikes = read_dut(args.dut_port, args.baud, args.dut_timeout)
    if latency_ms is None or fidelity is None:
        print("ERROR: did not receive FIDELITY+TIMING from the DUT (reset it and retry).")
        return 1
    if fidelity < 100.0:
        print(f"WARNING: on-device fidelity {fidelity:.1f}% < 100% -- the deployed model "
              f"does NOT match the reference; refusing to save the bench file.")
        return 1
    if device and device.lower().replace("-", "") not in args.device.replace("-", ""):
        print(f"NOTE: DUT reports DEVICE={device} but --device={args.device} (using --device).")

    path = bench_path(args.device)
    with open(path, "w") as f:
        json.dump(dict(device=args.device, device_reported=device,
                       fidelity_pct=fidelity, latency_ms=latency_ms, spikes=spikes),
                  f, indent=2)
    print(f"\n[save] {os.path.relpath(path)}")
    print(f"  fidelity {fidelity:.0f}%   latency {latency_ms:.4f} ms   "
          f"spikes {spikes if spikes is not None else '-'}")
    print(f"  next: battery power run ->  python hardware/measure_serial.py power "
          f"--device {args.device} --meter-port <port>")
    return 0


def cmd_power(args):
    """STEP 2: read power from the meter on battery, fuse with the bench file."""
    path = bench_path(args.device, args.bench_file)
    if not os.path.exists(path):
        print(f"ERROR: bench file {os.path.relpath(path)} not found. Run the bench step "
              f"first (DUT on USB):\n  python hardware/measure_serial.py bench "
              f"--device {args.device} --dut-port <port>")
        return 1
    with open(path) as f:
        bench = json.load(f)
    fidelity = float(bench.get("fidelity_pct", 0.0))
    latency_ms = args.latency_ms if args.latency_ms is not None else bench.get("latency_ms")
    spikes = bench.get("spikes")
    if latency_ms is None:
        print("ERROR: no latency in the bench file and no --latency-ms override given.")
        return 1
    if fidelity < 100.0:
        print(f"WARNING: bench fidelity {fidelity:.1f}% < 100%; refusing to save power numbers.")
        return 1
    print(f"[bench] {os.path.relpath(path)}: fidelity {fidelity:.0f}%  latency {latency_ms:.4f} ms")

    idles, actives, buses = read_meter(args.meter_port, args.baud,
                                       args.cycles, args.meter_timeout)
    if not actives:
        print("ERROR: no POWER lines from the meter (check marker wire / INA226 wiring).")
        return 1

    # Robust point estimate over all windows; spread (std) over the windows after
    # dropping the first, which the boot/fidelity compute can dirty (see docstring).
    # The std is the measurement error bar the reviews requested.
    idle_mW, active_mW, bus_V = (statistics.median(idles),
                                 statistics.median(actives),
                                 statistics.median(buses))
    spread = actives[1:] if len(actives) >= 3 else actives
    spread_i = idles[1:] if len(idles) >= 3 else idles
    active_std = statistics.stdev(spread) if len(spread) >= 2 else 0.0
    idle_std = statistics.stdev(spread_i) if len(spread_i) >= 2 else 0.0
    n_windows = len(actives)
    if active_mW <= idle_mW:
        print(f"WARNING: active_mW ({active_mW:.1f}) <= idle_mW ({idle_mW:.1f}); "
              f"check the marker signal and that the DUT is actually cycling.")

    acc_ref = device_accuracy(args.device)
    energy_uj = active_mW * latency_ms                     # mW * ms = uJ
    dyn_energy_uj = max(active_mW - idle_mW, 0.0) * latency_ms
    # latency is deterministic (fixed clock, no DVFS), so it carries no error;
    # propagate only the power spread. dyn combines idle+active in quadrature.
    energy_std = active_std * latency_ms
    dyn_std = (idle_std ** 2 + active_std ** 2) ** 0.5 * latency_ms
    substrate = device_substrate(args.device)

    out = hw_path(args.device)
    np.savez(out,
             substrate=substrate, acc=acc_ref,
             latency_ms=latency_ms, avg_spikes=spikes if spikes is not None else np.nan,
             avg_synops=np.nan, ref_agreement=1.0,
             idle_mW=idle_mW, active_mW=active_mW,
             idle_mW_std=idle_std, active_mW_std=active_std, n_windows=n_windows,
             energy_uj=energy_uj, dyn_energy_uj=dyn_energy_uj,
             energy_uj_std=energy_std, dyn_energy_uj_std=dyn_std)
    print(f"\n[save] {os.path.relpath(out)}  ({substrate})")
    print(f"  accuracy (=reference, fidelity {fidelity:.0f}%): {acc_ref*100:.1f}%")
    print(f"  latency {latency_ms:.3f} ms   bus {bus_V:.2f} V   ({n_windows} windows)")
    print(f"  idle {idle_mW:.1f} ± {idle_std:.1f} mW   active {active_mW:.1f} ± {active_std:.1f} mW")
    print(f"  energy/inf {energy_uj:.2f} ± {energy_std:.2f} uJ   "
          f"(dynamic {dyn_energy_uj:.2f} ± {dyn_std:.2f} uJ)")
    return 0


def main():
    ap = argparse.ArgumentParser(description="separate-host hardware power rig harness "
                                             "(decoupled bench + power steps)")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--device", required=True, choices=sorted(DEVICES),
                        help="which DUT is being measured (sets the substrate label "
                             "and the accuracy source)")
    common.add_argument("--baud", type=int, default=115200)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bench", parents=[common],
                       help="STEP 1: read DUT fidelity+latency over USB (no battery)")
    b.add_argument("--dut-port", required=True, help="DUT serial port, e.g. /dev/ttyACM0")
    b.add_argument("--dut-timeout", type=float, default=30.0)
    b.set_defaults(func=cmd_bench)

    p = sub.add_parser("power", parents=[common],
                       help="STEP 2: read meter power on battery and fuse with the bench file")
    p.add_argument("--meter-port", required=True, help="supermini serial port, e.g. /dev/ttyACM0")
    p.add_argument("--cycles", type=int, default=8,
                   help="POWER windows to collect; the median is the point estimate "
                        "and the std across them (first dropped) is the error bar")
    p.add_argument("--meter-timeout", type=float, default=90.0)
    p.add_argument("--bench-file", default=None, help="override path to bench_<device>.json")
    p.add_argument("--latency-ms", type=float, default=None,
                   help="override the bench latency (advanced; fidelity still gates from the bench file)")
    p.set_defaults(func=cmd_power)

    args = ap.parse_args()
    try:
        import serial  # noqa: F401
    except ImportError:
        print("ERROR: pyserial not installed.  pip install pyserial")
        return
    raise SystemExit(args.func(args) or 0)


if __name__ == "__main__":
    main()
