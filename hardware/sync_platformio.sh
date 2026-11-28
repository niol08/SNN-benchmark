#!/usr/bin/env bash
# sync_platformio.sh -- copy the canonical DUT sketches from this repo into the two
# PlatformIO projects that actually build/flash them. The repo's hardware/<dut>/<dut>.ino
# is the source of truth; PlatformIO compiles .cpp from src/, and an .ino that already
# #includes <Arduino.h> (all of ours do) is a drop-in .cpp. Each project selects ONE
# sketch per env via build_src_filter (see each platformio.ini), so all variants can
# coexist in src/.
#
# By default this copies only the NEW int8 / event-driven variants + their model
# headers, and does NOT touch your existing, already-flashed snn_dut.cpp / power_meter.cpp
# (float32 SNN + meter). Pass --all to also refresh those from the repo.
#
#   bash hardware/sync_platformio.sh          # copy int8 CNN + int8 SNN + event sketches
#   bash hardware/sync_platformio.sh --all    # also re-sync float32 SNN + meter
#
# Safe to re-run. Run the exporters first so the model headers exist:
#   venv/bin/python hardware/export_cnn.py
#   venv/bin/python hardware/export_snn_int8.py
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HW="$REPO/hardware"
S3="${S3_PROJECT:-$HOME/Documents/PlatformIO/Projects/SNN benchmark}"
PICO="${PICO_PROJECT:-$HOME/Documents/PlatformIO/Projects/SNN benchmark Pico}"
ALL=0; [[ "${1:-}" == "--all" ]] && ALL=1

copy() {  # copy() <src> <dstname> ; installs into both projects' src/
  local src="$1" name="$2"
  for proj in "$S3" "$PICO"; do
    if [[ -d "$proj/src" ]]; then
      cp "$src" "$proj/src/$name"
      echo "  -> $proj/src/$name"
    else
      echo "  !! missing project src dir: $proj/src (skipped)"
    fi
  done
}

echo "[sync] repo: $REPO"

# ---- model headers (must exist; regenerate with the exporters if not) ----
for h in "$HW/cnn_dut/model_cnn.h" "$HW/snn8_dut/model_snn8.h"; do
  [[ -f "$h" ]] || { echo "ERROR: $h not found -- run the matching exporter first."; exit 1; }
done
echo "[sync] model headers"
copy "$HW/cnn_dut/model_cnn.h"   "model_cnn.h"
copy "$HW/snn8_dut/model_snn8.h" "model_snn8.h"     # shared by snn8_dut + snn_event_dut

# ---- new DUT sketches (.ino -> .cpp) ----
echo "[sync] int8 CNN sketch"
copy "$HW/cnn_dut/cnn_dut.ino"               "cnn_dut.cpp"
echo "[sync] int8 SNN sketch"
copy "$HW/snn8_dut/snn8_dut.ino"             "snn8_dut.cpp"
echo "[sync] event-driven int8 SNN sketch"
copy "$HW/snn_event_dut/snn_event_dut.ino"   "snn_event_dut.cpp"

if [[ $ALL -eq 1 ]]; then
  echo "[sync] --all: refreshing float32 SNN + meter from the repo"
  [[ -f "$HW/snn_dut/model_data.h" ]] && copy "$HW/snn_dut/model_data.h" "model_data.h"
  copy "$HW/snn_dut/snn_dut.ino" "snn_dut.cpp"
  # the meter only builds in the ESP32-S3 project (esp32-c3 supermini env)
  if [[ -d "$S3/src" ]]; then
    cp "$HW/power_meter/power_meter.ino" "$S3/src/power_meter.cpp"
    echo "  -> $S3/src/power_meter.cpp"
  fi
fi

echo "[sync] done. Build/flash with e.g.:"
echo "  (ESP32-S3)  pio run -e s3_cnn -t upload        # or s3_snn8 / s3_snn_event / s3_dut"
echo "  (Pico)      pio run -e pico_cnn -t upload       # or pico_snn8 / pico_snn_event / pico"
echo "  (meter)     pio run -e supermini_meter -t upload   # in the ESP32-S3 project"
