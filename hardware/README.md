# Hardware deployment & power measurement (separate-host rig)

> **Naming note.** The kernel called "event-driven" in file names and older notes is
> the **tail-skip** kernel in the paper. All three SNN kernels already visit only the
> active input channels; this one also skips hidden-layer updates after the last input
> event. Build settings are described in [`platformio/README.md`](platformio/README.md).

The same trained SNN (`results/weights.npz`) that runs in PyTorch / Nengo / Brian2
is deployed to a physical edge microcontroller and its **real** inference power is
measured with an **INA226** current/voltage sensor. This complements the
technology-normalised energy _proxy_ (`src/energy.py`) with a measured, system-level
energy number.

**Separate-host measurement (no self-load).** A dedicated **ESP32 supermini** reads
the INA226 and the DUT's marker pin; the **device under test** (ESP32-S3 or Raspberry
Pi Pico) runs _only_ the model. The DUT never touches the sensor, so the I²C reads
and sampling loop add **zero self-load** to the measured current — unlike a device
that reads its own sensor. Both DUTs are on-device C re-implementations gated behind a
**fidelity check**: the board must reproduce the certified reference predictions
(`lif_spec.forward_reference`) before any power number is trusted.

| DUT                            | Model runs as             | Marker pin | Firmware                            |
| ------------------------------ | ------------------------- | ---------- | ----------------------------------- |
| **ESP32-S3**                   | float32 C, fidelity-gated | `GPIO2`    | `snn_dut/snn_dut.ino`               |
| **Raspberry Pi Pico** (RP2040) | float32 C, fidelity-gated | `GP15`     | `snn_dut/snn_dut.ino` (same sketch) |
| **ESP32 supermini** (meter)    | reads INA226 + marker     | —          | `power_meter/power_meter.ino`       |

> **This guide covers the `float32` reference deployment** — the shared, frozen SNN run
> in the same arithmetic as the numpy reference, which is the fidelity anchor. The
> **`int8` CNN, `int8` SNN, and event-driven SNN** firmware (the reviewers' "CNN and
> int8 variants of both models on the same boards" + "sparse/event-driven kernel" ask)
> live in `cnn_dut/`, `snn8_dut/`, and `snn_event_dut/`, are built through **PlatformIO
> under VS Code**, and are documented end-to-end — exporters, per-board build
> environments, bench + power run — in [`FIRMWARE.md`](FIRMWARE.md). All three are
> verified bit-exact against their `int8` numpy references and compile on both boards;
> `measure_serial.py` gains the device keys `esp32s3_snn8 / _snn_event / _cnn` (and the
> `pico2_*` equivalents) so each board+model is measured into its own file.

## Parts

- 2S 18650 Li-ion pack (2 cells in series, ~6.0–8.4 V) — **use a protected pack / BMS**
- Buck converter (accepts 8.4 V in, adjustable out) — e.g. MP1584 / LM2596
- INA226 current/voltage module (check its shunt marking — commonly `R002` = 2 mΩ)
- ESP32-S3 module (DUT), Raspberry Pi Pico module (DUT)
- ESP32 supermini (the power meter host)
- Jumpers; a multimeter (to set the buck output)

## Safety (read first)

- **Set the buck output to 5.0 V with a multimeter BEFORE connecting any board.** A
  mis-set buck can put 8 V into a 5 V pin and destroy a board.
- 2S Li-ion is high-energy. Never short the pack; use a protected pack or a BMS; check
  polarity twice; don't leave it charging/discharging unattended.
- Common all grounds, but **never tie the supermini's 5 V/3V3 rail to the DUT's** — only
  GND and the marker logic line cross between them (see below).

## The rig

```
  2S 18650 (6.0-8.4V)                              ESP32 supermini (METER)
        │                                          powered from workstation USB
        ▼                                          (NOT through the shunt)
   Buck converter  ── set to 5.0V ──┐                 │  │  │
        (OUT+)                      │            SDA◄──┘  │  └──►MARKER_IN (GP3*)
                                    ▼            SCL◄─────┘        ▲
                              INA226 IN+                           │ 3.3V logic
                                    │  (2 mΩ shunt inside)         │
                              INA226 IN- ──► DUT 5V / VSYS         │
                                    │                              │
                    INA226 VCC◄── supermini 3V3                    │
                    INA226 SDA/SCL ──► supermini I²C               │
                                                                   │
   DUT (ESP32-S3 or Pico): runs the model, toggles MARKER ──────┘
        idle = LOW   active = HIGH

   COMMON GROUND: battery- · buck- · INA226 GND · DUT GND · supermini GND
```

\* supermini pins (`I2C_SDA`, `I2C_SCL`, `MARKER_IN`) are `#define`d at the top of
`power_meter.ino`; defaults suit an ESP32-C3 supermini — **adjust to your variant**.

The INA226's internal shunt sits between `IN+` and `IN-`, so all DUT supply current is
measured, including the DUT's onboard 5 V→3V3 regulator loss (full-system energy). The
supermini bins each INA226 sample by the marker level: LOW → idle window, HIGH → active
window.

## Firmware protocol

**DUT** (`snn_dut.ino`) prints once at boot, then cycles silently:

```
DEVICE=ESP32-S3
FIDELITY agree=50/50 pct=100.0
TIMING latency_ms=.. spikes=706.4
READY_FOR_POWER
```

then loops forever: `{ marker LOW ~3 s (idle) ; marker HIGH ~5 s continuous inference (active) }`.

**Meter** (`power_meter.ino`) streams one line per completed active window:

```
POWER idle_mW=.. active_mW=.. bus_V=.. n_idle=.. n_active=..
```

---

## Step by step

### 1. Set the buck output to 5.0 V

Connect the 2S pack to the buck IN+/IN−. With **nothing** on the output, turn the buck's
trimpot until a multimeter across OUT+/OUT− reads **5.00 V**. Disconnect the pack.

### 2. Wire the rig

Follow the diagram above: buck OUT+ → INA226 `IN+`; INA226 `IN−` → DUT `5V`/`VSYS`;
INA226 `VCC` → supermini `3V3`; INA226 `SDA/SCL` → supermini I²C (`GPIO8/9` default);
DUT marker (`GPIO2` on ESP32-S3, `GP15` on Pico) → supermini `MARKER_IN` (`GPIO3`
default); **all grounds common**. Leave the pack disconnected until you flash.

### 3. Install toolchains & libraries (Arduino IDE)

- **ESP32-S3 & supermini:** Boards Manager → _esp32 by Espressif_.
- **Pico:** Boards Manager → _Raspberry Pi Pico/RP2040/RP2350 by Earle Philhower_
  (add the board-manager URL from that project's README).
- **INA226 library (supermini only):** Library Manager → **INA226 by Rob Tillaart**.
- The DUT needs **no** libraries.

### 4. Export the model & flash

```bash
venv/bin/python hardware/export_weights.py         # writes hardware/snn_dut/model_data.h (~124 KB)
```

- Open `hardware/snn_dut/snn_dut.ino`, select **ESP32-S3**, upload. Repeat with the
  board set to **Raspberry Pi Pico**, upload to the Pico. (Same sketch; the marker
  pin is chosen automatically per board.)
- Open `hardware/power_meter/power_meter.ino`, select your **supermini**, set
  `R_SHUNT_OHMS`/pins if needed, upload.

### 5. Bench run — capture fidelity + latency over USB (no battery)

Plug **only** the DUT into the workstation with a **normal** USB cable (no battery, no
shunt yet) and run:

```bash
pip install pyserial     # once
venv/bin/python hardware/measure_serial.py bench --device esp32s3 --dut-port /dev/ttyACM0
```

Reset the DUT when prompted. The harness reads the boot report and — **only if fidelity
is 100 %** — saves `results/bench_esp32s3.json` (device, fidelity, latency, spikes):

```
FIDELITY agree=50/50 pct=100.0
TIMING latency_ms=.. spikes=706.4
```

If `pct` is not `100.0`, the deployed model does not match the reference — fix that
before measuring power (the harness refuses to save the bench file). Repeat with
`--device pico2` and the Pico's port.

> **Why the bench run settles fidelity + latency.** Both are **power-source-independent**:
> fidelity is deterministic `float32` math (bit-identical on USB or battery), and latency
> is `cycles / clock` with a crystal+PLL clock that does not scale with supply voltage. So
> only the **power** number actually needs the battery rig (Step 6). This also sidesteps a
> hardware fact you may have hit: the **ESP32-S3's USB needs VBUS** (the cable's 5 V) to
> enumerate, so a VBUS-cut cable makes its serial port invisible — which is exactly why we
> read _nothing_ from the DUT during the battery run.

### 6. Battery run — capture power (DUT off USB; only the supermini on USB)

Now power the DUT from the **battery through the INA226** and **unplug the DUT's USB
entirely** — it does not need it. On battery the DUT boots, self-checks fidelity
internally, and cycles the marker; the only board on workstation USB is the
**supermini**. Run:

```bash
venv/bin/python hardware/measure_serial.py power --device esp32s3 --meter-port /dev/ttyACM0
```

The harness medians `active_mW`/`idle_mW` over several meter cycles, loads
`results/bench_esp32s3.json` from Step 5, and writes `results/hardware_esp32s3.npz`
(only if the bench fidelity was 100 %). Re-run with `--device pico2` for the second
board — it writes a separate `results/hardware_pico2.npz`, so the two never collide.

Energy/inference = `active_mW × latency_ms`; dynamic = `(active − idle) × latency`.

> Removing the DUT's USB during the battery run also guarantees the host cannot
> back-power the shunt through VBUS, so no data-only lead or taped-pin cable is needed.

### 7. Fold hardware into the comparison

```bash
venv/bin/python src/summary.py
```

The measured device appears in a **separate "Measured hardware" section** (real power),
kept distinct from the per-operation energy proxy of the simulation table — they answer
different questions (algorithmic op-energy vs full-SoC system energy).

---

## Notes

- **Shunt value:** set `R_SHUNT_OHMS` in `power_meter.ino` to your module's marking.
  At tens of mA a larger shunt (e.g. 100 mΩ) gives finer resolution; the firmware uses
  16× hardware averaging either way.
- **Each DUT is measured separately, into its own file** — the `power` step writes
  `results/hardware_<device>.npz` (e.g. `hardware_esp32s3.npz`, `hardware_pico2.npz`),
  so running the second board never overwrites the first. `src/summary.py` globs
  `hardware_*.npz` and shows one "Measured hardware" row per board automatically.
- **Supermini pins vary by board.** The `#define`s at the top of `power_meter.ino` are
  the only thing to change for a different supermini variant.
