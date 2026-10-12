/*
 * snn8_dut.ino -- on-device FIXED-POINT INT8 replay of the trained shared SNN, as a
 * DEVICE UNDER TEST in the separate-host power rig. Portable across both DUTs:
 *   * ESP32-S3            (Arduino ESP32 core)
 *   * Raspberry Pi Pico   (arduino-pico core, Earle Philhower; RP2040, no FPU)
 *
 * This is the SNN half of the reviewers' "int8 variants of both models" ask. Unlike
 * snn_dut.ino (float32), this kernel is INTEGER-ONLY: the LIF membrane state is held
 * in Q16 fixed point (int64), the leak is a fixed-point multiply, and the weights are
 * int8. On the RP2040 (no FPU) that removes the soft-float emulation that makes the
 * float32 SNN ~9x slower there.
 *
 * The arithmetic is bit-identical to the numpy reference `int8_lif` in
 * hardware/export_snn_int8.py (Q16 state; leak = (state*BETA_Q + Q_HALF) >> QBITS;
 * threshold at Q_ONE == real 1.0). model_snn8.h holds the int8 weights, the per-column
 * Q16 weight scales, and a verification set with the int8 reference's predictions.
 * The on-device fidelity gate requires device preds == VS_REF_PRED.
 *
 * SEPARATE-HOST MEASUREMENT: identical marker/phase protocol to snn_dut.ino.
 * Libraries: none beyond the board core.
 */
#include <Arduino.h>
#include "model_snn8.h"

#if defined(ARDUINO_ARCH_ESP32) || defined(ESP32)
  #define MARKER_PIN 2
  static const char *DUT_NAME = "ESP32-S3";
#else
  #define MARKER_PIN 15
  static const char *DUT_NAME = "pico2";
#endif

#define REPS_TIMING 40
#define IDLE_MS     3000
#define ACTIVE_MS   5000

static int64_t U[N_HIDDEN];
static int64_t Vout[N_CLASSES];
static int64_t out_max[N_CLASSES];
static int32_t acc1[N_HIDDEN];
static volatile uint32_t g_sink = 0;

// Fixed-point LIF classify, bit-identical to numpy int8_lif. chan_ptr points at
// sample s's first active channel in VS_CHAN; advanced past this sample. Adds this
// sample's hidden-spike count to *spikes; returns the predicted class.
static int classify(int s, const uint8_t **chan_ptr, uint32_t *spikes) {
  const uint8_t *cp = *chan_ptr;
  for (int h = 0; h < N_HIDDEN; h++) U[h] = 0;
  for (int k = 0; k < N_CLASSES; k++) { Vout[k] = 0; out_max[k] = -(int64_t)1 << 62; }

  for (int t = 0; t < T_STEPS; t++) {
    // input current: acc1[h] = sum of W1Q[c][h] over active input channels c
    for (int h = 0; h < N_HIDDEN; h++) acc1[h] = 0;
    uint16_t nc = VS_TCOUNT[s * T_STEPS + t];
    for (uint16_t e = 0; e < nc; e++) {
      const int8_t *w1row = W1Q[*cp++];
      for (int h = 0; h < N_HIDDEN; h++) acc1[h] += w1row[h];
    }
    // leak (fixed-point multiply, round-half-up) + integrate input current
    for (int h = 0; h < N_HIDDEN; h++)
      U[h] = ((U[h] * BETA_H_Q + Q_HALF) >> QBITS)
             + (int64_t)W1SCALE_Q[h] * acc1[h];
    // leak output membrane first
    for (int k = 0; k < N_CLASSES; k++)
      Vout[k] = (Vout[k] * BETA_O_Q + Q_HALF) >> QBITS;
    // threshold, integrate output current, reset
    for (int h = 0; h < N_HIDDEN; h++) {
      if (U[h] >= Q_ONE) {
        (*spikes)++;
        const int8_t *w2row = W2Q[h];
        for (int k = 0; k < N_CLASSES; k++)
          Vout[k] += (int64_t)W2SCALE_Q[k] * w2row[k];
        U[h] = 0;
      }
    }
    // track max-over-time of the output membrane
    for (int k = 0; k < N_CLASSES; k++)
      if (Vout[k] > out_max[k]) out_max[k] = Vout[k];
  }
  *chan_ptr = cp;

  int pred = 0;
  for (int k = 1; k < N_CLASSES; k++)
    if (out_max[k] > out_max[pred]) pred = k;
  return pred;
}

static uint32_t run_pass() {
  const uint8_t *cp = VS_CHAN;
  uint32_t sp = 0;
  for (int s = 0; s < NV; s++) classify(s, &cp, &sp);
  return sp;
}

void setup() {
  Serial.begin(115200);
  delay(3000);
  pinMode(MARKER_PIN, OUTPUT);
  digitalWrite(MARKER_PIN, LOW);

  Serial.println("=== SNN DUT (int8 fixed-point, separate-host power rig) ===");
  Serial.print("DEVICE="); Serial.println(DUT_NAME);
  Serial.println("MODEL=int8-SNN");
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
  Serial.println("READY_FOR_POWER");
}

void loop() {
  digitalWrite(MARKER_PIN, LOW);
  delay(IDLE_MS);

  digitalWrite(MARKER_PIN, HIGH);
  uint32_t t0 = millis();
  uint32_t sp = 0;
  while (millis() - t0 < ACTIVE_MS) sp += run_pass();
  g_sink += sp;
  digitalWrite(MARKER_PIN, LOW);
}
