# PlatformIO project files

Copies of the `platformio.ini` files of the two projects used for the measurements
(`esp32s3/` also holds the ESP32-C3 meter environment). Each project compiles the
sketches from its own `src/` folder; `../sync_platformio.sh` copies them there.

Notes on the measured builds:

* **Optimisation level.** The ESP32-S3 file asks for `-O3`, but the Arduino framework
  appends `-Os` after it, and GCC uses the last flag. The debug information in the
  built firmware lists both in that order, so the effective level was `-Os`. The Pico
  builds use the framework default, also `-Os`.
* **Float32 sketch copies.** The `snn_dut.cpp` files in the two projects are not
  identical to `../snn_dut/snn_dut.ino`. When compared on 2026-11-28, the ESP32-S3 copy
  differed in the board-name string and start-up delay, and the Pico copy in the
  board-name string and `REPS_TIMING` (1 instead of 40, the number of timing passes).
  These are the current local files; we did not keep a snapshot of each flashed build.
  The other device sketches matched the repository.
