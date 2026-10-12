# Firmware: running the models on the MCUs (PlatformIO / VS Code)

This is the step-by-step for flashing the four DUT firmwares onto the two boards and
capturing fidelity, latency and power. It reflects the actual toolchain used for the
paper: **PlatformIO inside VS Code**, the Arduino framework, `espressif32` for the
ESP32-S3 and the `earlephilhower` arduino-pico core for the Raspberry Pi Pico (RP2040).

The models on the boards:

| firmware (repo sketch)               | model                         | precision | boards        |
|--------------------------------------|-------------------------------|-----------|---------------|
| `snn_dut/snn_dut.ino`                | LIF SNN (shared, frozen)      | float32   | ESP32-S3, Pico |
| `snn8_dut/snn8_dut.ino`              | same LIF SNN                  | **int8**  | ESP32-S3, Pico |
| `snn_event_dut/snn_event_dut.ino`    | same LIF SNN, early-stop      | **int8**  | ESP32-S3, Pico |
| `cnn_dut/cnn_dut.ino`                | CNN baseline                  | **int8**  | ESP32-S3, Pico |
| `power_meter/power_meter.ino`        | INA226 meter (not a model)    | —         | ESP32-C3 supermini |

Every DUT firmware runs the **same on-device fidelity gate**: it classifies the
embedded verification samples and checks its predictions against `VS_REF_PRED` (the
numpy reference baked into the model header). A correct flash prints `pct=100.0`.

> The int8 datapaths are integer-only by design. On the Pico (RP2040, **no FPU**) the
> float32 SNN runs in soft-float; the int8 firmwares have no floating point in the
> inference loop, which is the point of measuring them on that board.

---

## 0. One-time: generate the model headers (on the workstation)

The headers and the accuracy sidecars are produced by the exporters in the main repo
(`/home/niol08/projects/snn-benchmark`):

```bash
cd /home/niol08/projects/snn-benchmark
venv/bin/python hardware/export_weights.py      # float32 SNN -> snn_dut/model_data.h
venv/bin/python hardware/export_cnn.py          # int8 CNN   -> cnn_dut/model_cnn.h  (+ results/cnn_int8.json)
venv/bin/python hardware/export_snn_int8.py     # int8 SNN   -> snn8_dut/model_snn8.h AND snn_event_dut/model_snn8.h (+ results/snn_int8.json)
```

Optional, all on the host (no board needed) — prove the C ports are bit-exact to the
numpy references before flashing:

```bash
cc -O2 -I hardware/cnn_dut        hardware/test_cnn_port.c        -o /tmp/t && /tmp/t   # 30/30
cc -O2 -I hardware/snn8_dut       hardware/test_snn8_port.c       -o /tmp/t && /tmp/t   # 50/50
cc -O2 -I hardware/snn_event_dut  hardware/test_snn_event_port.c  -o /tmp/t && /tmp/t   # 50/50
venv/bin/python hardware/verify_snn_event.py    # event kernel == dense kernel, bit-for-bit
```

## 1. One-time: copy the sketches into the PlatformIO projects

The repo's `hardware/<dut>/<dut>.ino` files are the source of truth. The two
PlatformIO projects compile `.cpp` from their `src/` directories; an `.ino` that
`#include <Arduino.h>` (all of ours do) is a drop-in `.cpp`. The sync script copies
each sketch (as `.cpp`) plus its model header into both projects:

```bash
cd /home/niol08/projects/snn-benchmark
bash hardware/sync_platformio.sh          # int8 CNN + int8 SNN + event-driven variants
bash hardware/sync_platformio.sh --all    # ALSO refresh the float32 SNN + meter (optional)
```

Projects targeted (already configured):
- `~/Documents/PlatformIO/Projects/SNN benchmark`      → ESP32-S3 DUT **and** the ESP32-C3 meter
- `~/Documents/PlatformIO/Projects/SNN benchmark Pico` → Raspberry Pi Pico DUT

Each project's `platformio.ini` defines one **environment per firmware**; the
`build_src_filter` picks exactly one sketch so they never collide on `setup()/loop()`:

| board     | float32 SNN | int8 SNN   | event int8 SNN   | int8 CNN  | meter              |
|-----------|-------------|------------|------------------|-----------|--------------------|
| ESP32-S3  | `s3_dut`    | `s3_snn8`  | `s3_snn_event`   | `s3_cnn`  | `supermini_meter`  |
| Pico      | `pico`      | `pico_snn8`| `pico_snn_event` | `pico_cnn`| —                  |

## 2. Build / flash a firmware

In the VS Code PlatformIO sidebar pick the env and hit **Upload**, or on the CLI:

```bash
# ESP32-S3 (from the "SNN benchmark" project dir)
pio run -e s3_snn8      -t upload      # int8 SNN
pio run -e s3_snn_event -t upload      # event-driven int8 SNN
pio run -e s3_cnn       -t upload      # int8 CNN
pio run -e s3_dut       -t upload      # float32 SNN

# Pico (from the "SNN benchmark Pico" project dir) — hold BOOTSEL on first flash
pio run -e pico_snn8      -t upload
pio run -e pico_snn_event -t upload
pio run -e pico_cnn       -t upload
pio run -e pico           -t upload
```

All six int8 images have been confirmed to compile for both targets (ESP32-S3 flash
≤17%, Pico flash ≤16%), so there is plenty of headroom.

## 3. Bench check over USB — the fidelity gate (no battery)

With the DUT on a normal USB cable, open the serial monitor (115200) or use the
harness. Each firmware prints its banner, then:

```
DEVICE=ESP32-S3
MODEL=int8-SNN
FIDELITY agree=50/50 pct=100.0        <-- MUST be 100.0
TIMING latency_ms=1.2345 spikes=730.6
READY_FOR_POWER
```

Capture it with the harness (writes `results/bench_<device>.json`):

```bash
cd /home/niol08/projects/snn-benchmark
venv/bin/python hardware/measure_serial.py bench --device esp32s3_snn8      --dut-port /dev/ttyACM0
venv/bin/python hardware/measure_serial.py bench --device pico2_cnn         --dut-port /dev/ttyACM0
# device keys: esp32s3, esp32s3_snn8, esp32s3_snn_event, esp32s3_cnn,
#              pico2,   pico2_snn8,   pico2_snn_event,   pico2_cnn
```

The harness refuses to save unless fidelity == 100 % (a lower number means the flashed
header does not match the reference). `pct=100.0` on the int8 firmwares is the on-board
confirmation of the bit-exactness the host C-port tests already proved.

## 4. Battery power run — the separate-host meter

Wire the rig once (see `README.md` for the full diagram): **2S battery → buck @ 5.0 V →
INA226 (shunt in series) → DUT 5 V**. The ESP32-C3 supermini reads the INA226 over I²C
and is powered from **workstation USB** (never through the shunt, so it adds no
self-load); it watches the DUT's MARKER pin (ESP32-S3 GPIO2 / Pico GP15) and bins power
into idle (LOW) and active (HIGH) windows. Flash it once with `supermini_meter`.

Run the DUT on battery with its USB **unplugged** (so it can't back-power the shunt),
and read the meter over its own USB:

```bash
venv/bin/python hardware/measure_serial.py power --device esp32s3_snn8 --meter-port /dev/ttyACM1 --cycles 8
```

This medians several `POWER idle_mW=.. active_mW=.. bus_V=..` windows, fuses them with
the bench latency, pulls the **correct accuracy for that model** from the exporter's
JSON sidecar (int8 CNN 83.8 %, int8 SNN 41.9 %, float32 SNN 42.4 %), and writes
`results/hardware_<device>.npz` with power error bars (± std across windows).

## 5. Aggregate

```bash
venv/bin/python src/summary.py          # one row per hardware_*.npz (per board+model)
venv/bin/python figs/make_figures.py    # regenerate the figure PDFs
```

`summary.py` globs `results/hardware_*.npz`, so each board/model you measure adds its
own row and never clobbers another.

---

### Repeat matrix

For the full reviewer ask ("CNN and int8 variants of both models on the same boards"),
the bench + power steps are run for each of these `--device` keys:

```
esp32s3            esp32s3_snn8   esp32s3_snn_event   esp32s3_cnn
pico2              pico2_snn8     pico2_snn_event     pico2_cnn
```

Flash the matching env, run `bench` over USB (confirm `pct=100.0`), then `power` on the
battery. That produces the full measured-silicon comparison of float32 vs int8, dense
vs event-driven, and SNN vs CNN on both an FPU MCU (ESP32-S3) and a soft-float MCU (Pico).
