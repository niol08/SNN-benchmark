/*
 * snn_event_dut.ino -- on-device EVENT-DRIVEN (early-stop) int8 LIF SNN, as a DEVICE
 * UNDER TEST in the separate-host power rig. Portable across both DUTs:
 *   * ESP32-S3            (Arduino ESP32 core)
 *   * Raspberry Pi Pico   (arduino-pico core, Earle Philhower; RP2040, no FPU)
 *
 * SAME model and weights as snn8_dut.ino (shares model_snn8.h, kept in sync by
 * export_snn_int8.py). The ONLY difference is the execution schedule: this kernel
 * exploits the temporal sparsity of SHD -- after a sample's last input event, no
 * hidden neuron can cross threshold again (the leak is contractive and U < threshold
 * is invariant), so the hidden layer is frozen for the tail. We skip the hidden leak,
 * the threshold scan and the W2 accumulation on those steps; we KEEP leaking the
 * output membrane and tracking its max-over-time, because that can still move. This
 * is BIT-EXACT, not approximate: predictions and spike counts are identical to the
 * dense kernel (proven in hardware/verify_snn_event.py over all 2264 test samples).
 *
 * Interior empty steps also skip the threshold scan (no input => no spike). The
 * fidelity gate is therefore identical to snn8_dut.ino: device preds == VS_REF_PRED.
 *
 * The point of this sketch is the MEASURED latency delta vs snn8_dut.ino on the same
 * board -- the honest, quotable speedup of event-driven execution on THIS workload
 * (whose only exploitable sparsity is the empty tail; see verify_snn_event.py).
 *
 * SEPARATE-HOST MEASUREMENT: identical marker/phase protocol to snn8_dut.ino.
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

// Event-driven LIF classify. Identical arithmetic to snn8_dut.ino's classify(), but
// once t passes this sample's last input step (t_last) the hidden layer is frozen and
// only the output membrane is leaked -- bit-exact, and where the latency is saved.
static int classify(int s, const uint8_t **chan_ptr, uint32_t *spikes) {
  const uint8_t *cp = *chan_ptr;
  const uint16_t *tc = &VS_TCOUNT[s * T_STEPS];

  // last timestep carrying any input event for this sample (-1 if none)
  int t_last = -1;
  for (int t = 0; t < T_STEPS; t++) if (tc[t]) t_last = t;

  for (int h = 0; h < N_HIDDEN; h++) U[h] = 0;
  for (int k = 0; k < N_CLASSES; k++) { Vout[k] = 0; out_max[k] = -(int64_t)1 << 62; }

  for (int t = 0; t < T_STEPS; t++) {
    uint16_t nc = tc[t];

    if (t <= t_last) {
      // ---- active region: full hidden dynamics ----
      for (int h = 0; h < N_HIDDEN; h++) acc1[h] = 0;
      for (uint16_t e = 0; e < nc; e++) {
        const int8_t *w1row = W1Q[*cp++];
        for (int h = 0; h < N_HIDDEN; h++) acc1[h] += w1row[h];
      }
      for (int h = 0; h < N_HIDDEN; h++)
        U[h] = ((U[h] * BETA_H_Q + Q_HALF) >> QBITS)
               + (int64_t)W1SCALE_Q[h] * acc1[h];
      for (int k = 0; k < N_CLASSES; k++)
        Vout[k] = (Vout[k] * BETA_O_Q + Q_HALF) >> QBITS;
      if (nc) {                                  // spikes only possible on input steps
        for (int h = 0; h < N_HIDDEN; h++) {
          if (U[h] >= Q_ONE) {
            (*spikes)++;
            const int8_t *w2row = W2Q[h];
            for (int k = 0; k < N_CLASSES; k++)
              Vout[k] += (int64_t)W2SCALE_Q[k] * w2row[k];
            U[h] = 0;
          }
        }
      }
    } else {
      // ---- frozen tail: hidden layer proven quiescent; only leak the output ----
      for (int k = 0; k < N_CLASSES; k++)
        Vout[k] = (Vout[k] * BETA_O_Q + Q_HALF) >> QBITS;
    }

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

  Serial.println("=== SNN DUT (int8 event-driven early-stop, separate-host power rig) ===");
  Serial.print("DEVICE="); Serial.println(DUT_NAME);
  Serial.println("MODEL=int8-SNN-event");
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
