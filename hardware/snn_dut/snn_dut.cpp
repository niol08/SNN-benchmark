/*
 * snn_dut.ino -- on-device replay of the trained shared SNN, as the DEVICE UNDER
 * TEST (DUT) in the separate-host power rig. Portable across the two DUTs:
 *   * ESP32-S3            (Arduino ESP32 core)
 *   * Raspberry Pi Pico 2 (arduino-pico core, Earle Philhower)
 * The exact same float32 code runs on both, so both are certified against the
 * reference by the same on-device fidelity gate.
 *
 * The discrete LIF update below is the SAME update certified in src/lif_spec.py
 * (forward_reference) and replayed in PyTorch / Nengo / Brian2:
 *     U    <- BETA_HIDDEN*U + x@W1 ;  S = (U>=THRESHOLD) ;  U[S] <- 0
 *     Vout <- BETA_OUT*Vout + S@W2 ;  out_max <- max(out_max, Vout)
 *     pred  = argmax(out_max)
 * Weights, constants and a verification set (with the reference predictions) are
 * baked in by hardware/export_weights.py -> model_data.h.
 *
 * SEPARATE-HOST MEASUREMENT (no self-load): this DUT does NOT read any current
 * sensor. It only runs the model and toggles MARKER_PIN so a *separate* ESP32
 * supermini (running power_meter.ino) can read an INA226 in series with this
 * board's 5 V supply and bin power by MARKER level. The DUT reports fidelity and
 * latency on its own serial; the supermini reports power on its own serial. See
 * hardware/README.md.
 *
 * Phases:
 *   1. FIDELITY : classify every embedded sample once, compare to VS_REF_PRED
 *                 (marker LOW). Power numbers are only meaningful if this is 100%.
 *   2. TIMING   : measure per-sample latency (marker HIGH during the timed region).
 *   3. loop()   : forever { idle window (marker LOW) ; active window of continuous
 *                 inference (marker HIGH) } so the supermini catches repeated clean
 *                 idle / active power windows without any host time-sync.
 *
 * Libraries: none beyond the board core (no INA / I2C on the DUT).
 */
#include <Arduino.h>
#include "model_data.h"

// ---- board-specific marker pin (3.3 V logic on both; no level shifting) ----
#if defined(ARDUINO_ARCH_ESP32) || defined(ESP32)
  #define MARKER_PIN 2          // ESP32-S3: GPIO2 -> supermini marker input
  static const char *BOARD_NAME = "ESP32-S3";
#else
  #define MARKER_PIN 15         // Pico 2 (arduino-pico): GP15 -> supermini marker input
  static const char *BOARD_NAME = "Pico2";
#endif

#define REPS_TIMING 40          // passes over the NV samples for the latency measurement
#define IDLE_MS     3000        // marker-LOW idle window (baseline power)
#define ACTIVE_MS   5000        // marker-HIGH continuous-inference window (active power)

static float U[N_HIDDEN];
static float Vout[N_CLASSES];
static float out_max[N_CLASSES];
static volatile uint32_t g_sink = 0;   // keeps the compiler from eliding classify()

// Classify verification sample s (index into the embedded arrays).
// chan_ptr must point at the first active channel of sample s in VS_CHAN.
// Returns predicted class; adds this sample's hidden-spike count to *spikes.
static int classify(int s, const uint8_t **chan_ptr, uint32_t *spikes) {
  const uint8_t *cp = *chan_ptr;
  for (int h = 0; h < N_HIDDEN; h++) U[h] = 0.0f;
  for (int k = 0; k < N_CLASSES; k++) { Vout[k] = 0.0f; out_max[k] = -1e30f; }

  for (int t = 0; t < T_STEPS; t++) {
    // 1+2. leak then add this step's input current: U = BETA_HIDDEN*U + x@W1
    for (int h = 0; h < N_HIDDEN; h++) U[h] *= BETA_HIDDEN;
    uint16_t nc = VS_TCOUNT[s * T_STEPS + t];
    for (uint16_t e = 0; e < nc; e++) {
      const float *w1row = W1[*cp++];          // W1[channel][:]
      for (int h = 0; h < N_HIDDEN; h++) U[h] += w1row[h];
    }
    // 3+4. threshold, accumulate output current, reset
    for (int k = 0; k < N_CLASSES; k++) Vout[k] *= BETA_OUT;   // leak output first
    for (int h = 0; h < N_HIDDEN; h++) {
      if (U[h] >= THRESHOLD) {
        (*spikes)++;
        const float *w2row = W2[h];             // W2[h][:]
        for (int k = 0; k < N_CLASSES; k++) Vout[k] += w2row[k];
        U[h] = 0.0f;
      }
    }
    // 5. track max-over-time of the output membrane
    for (int k = 0; k < N_CLASSES; k++)
      if (Vout[k] > out_max[k]) out_max[k] = Vout[k];
  }
  *chan_ptr = cp;                               // advance to next sample's events

  int pred = 0;
  for (int k = 1; k < N_CLASSES; k++)
    if (out_max[k] > out_max[pred]) pred = k;
  return pred;
}

// Run one full pass over all NV embedded samples; returns total hidden spikes.
static uint32_t run_pass() {
  const uint8_t *cp = VS_CHAN;
  uint32_t sp = 0;
  for (int s = 0; s < NV; s++) classify(s, &cp, &sp);
  return sp;
}

void setup() {
  Serial.begin(115200);
  delay(300);
  pinMode(MARKER_PIN, OUTPUT);
  digitalWrite(MARKER_PIN, LOW);

  Serial.println("=== SNN DUT (separate-host power rig) ===");
  Serial.print("DEVICE="); Serial.println(BOARD_NAME);
  Serial.print("NV="); Serial.print(NV);
  Serial.print(" T="); Serial.print(T_STEPS);
  Serial.print(" H="); Serial.print(N_HIDDEN);
  Serial.print(" K="); Serial.println(N_CLASSES);

  // ---------- PHASE 1: fidelity (marker LOW) ----------
  const uint8_t *cp = VS_CHAN;
  uint32_t dummy = 0;
  int agree = 0;
  for (int s = 0; s < NV; s++) {
    int pred = classify(s, &cp, &dummy);
    if (pred == VS_REF_PRED[s]) agree++;
  }
  Serial.print("FIDELITY agree="); Serial.print(agree);
  Serial.print("/"); Serial.print(NV);
  Serial.print(" pct="); Serial.println(100.0f * agree / NV, 1);

  // ---------- PHASE 2: latency (marker HIGH during the timed region) ----------
  uint32_t total_spikes = 0;
  digitalWrite(MARKER_PIN, HIGH);
  uint32_t t0 = micros();
  for (int r = 0; r < REPS_TIMING; r++) total_spikes += run_pass();
  uint32_t elapsed_us = micros() - t0;
  digitalWrite(MARKER_PIN, LOW);
  uint32_t n_inf = (uint32_t)REPS_TIMING * NV;
  float latency_ms = (float)elapsed_us / 1000.0f / n_inf;
  float avg_spikes = (float)total_spikes / n_inf;

  Serial.print("TIMING latency_ms="); Serial.print(latency_ms, 4);
  Serial.print(" spikes="); Serial.println(avg_spikes, 1);
  Serial.println("READY_FOR_POWER");   // supermini may now capture idle/active windows
}

// Repeating idle / active cycle so the separate meter can average many windows.
// No serial output in here: during the battery power run the DUT's USB is unplugged
// entirely (the host reads only the meter), so the measured rail carries no serial-TX.
void loop() {
  digitalWrite(MARKER_PIN, LOW);                       // ---- idle window ----
  delay(IDLE_MS);

  digitalWrite(MARKER_PIN, HIGH);                      // ---- active window ----
  uint32_t t0 = millis();
  uint32_t sp = 0;
  while (millis() - t0 < ACTIVE_MS) sp += run_pass();
  g_sink += sp;                                        // defeat dead-code elimination
  digitalWrite(MARKER_PIN, LOW);
}
