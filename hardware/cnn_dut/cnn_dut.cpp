/*
 * cnn_dut.ino -- on-device INT8 replay of the trained CNN baseline, as a DEVICE
 * UNDER TEST (DUT) in the separate-host power rig. Portable across both DUTs:
 *   * ESP32-S3            (Arduino ESP32 core)
 *   * Raspberry Pi Pico   (arduino-pico core, Earle Philhower; RP2040, no FPU)
 *
 * This is the reviewers' primary hardware ask: run the CNN -- and an int8 variant
 * of it -- on the SAME boards as the SNN, so the proxy-energy comparison is checked
 * against measured silicon. The datapath here is INTEGER-ONLY (int8 weights/acts,
 * int32 accumulators, int64 fixed-point requantization). On the RP2040 that matters:
 * int8 has no floating point at all, so it sidesteps the soft-float emulation that
 * makes the float32 SNN ~9x slower there.
 *
 * The arithmetic below is bit-identical to the numpy reference `int8_infer` in
 * hardware/export_cnn.py, which quantized this model and embedded the weights, the
 * per-channel requant multipliers, and a verification set into model_cnn.h. The
 * on-device fidelity gate requires device predictions == VS_REF_PRED (the int8
 * reference's predictions); the fp32->int8 accuracy cost (~0.3 pts) is reported by
 * the exporter, not here.
 *
 * SEPARATE-HOST MEASUREMENT (no self-load): identical protocol to snn_dut.ino. The
 * DUT reads no sensor; it toggles MARKER_PIN so a separate ESP32 supermini reads the
 * INA226 and bins power by marker level. Phases: FIDELITY (marker LOW) -> TIMING
 * (marker HIGH) -> loop { idle LOW ; active HIGH }.
 *
 * Libraries: none beyond the board core.
 */
#include <Arduino.h>
#include "model_cnn.h"

// ---- board-specific marker pin (3.3 V logic on both; no level shifting) ----
#if defined(ARDUINO_ARCH_ESP32) || defined(ESP32)
  #define MARKER_PIN 2          // ESP32-S3: GPIO2 -> supermini marker input
  static const char *DUT_NAME = "ESP32-S3";
#else
  #define MARKER_PIN 15         // Pico (arduino-pico): GP15 -> supermini marker input
  static const char *DUT_NAME = "pico2";
#endif

#define REPS_TIMING 40          // passes over the NV samples for the latency measurement
#define IDLE_MS     3000        // marker-LOW idle window (baseline power)
#define ACTIVE_MS   5000        // marker-HIGH continuous-inference window (active power)

// ---- activation buffers (int8) + int32 logits.  ~16.7 KB SRAM total ----
static int8_t  xin[C_IN][T_IN];      // reconstructed binary {0,1} input (S0 = 1.0)
static int8_t  a1[C1][T_IN];         // conv1 out (ReLU'd int8)
static int8_t  a1p[C1][T1];          // + maxpool -> length T1
static int8_t  a2[C2][T1];           // conv2 out (ReLU'd int8)
static int8_t  a2p[C2][T2];          // + maxpool -> length T2 (flattened for FC1)
static int8_t  a3[FC1_OUT];          // fc1 out (ReLU'd int8)
static int32_t logits[N_CLASSES];
static volatile uint32_t g_sink = 0; // keeps the compiler from eliding classify()

// Per-channel fixed-point requantize: round(acc * M0 / 2^shift). int64 product,
// arithmetic right shift with round-half-up -- identical to export_cnn.py `requant`.
static inline int32_t requant(int32_t acc, int32_t M0, int32_t shift) {
  int64_t prod = (int64_t)acc * (int64_t)M0;
  int64_t half = (int64_t)1 << (shift - 1);
  return (int32_t)((prod + half) >> shift);
}

static inline int8_t relu8(int32_t v) {          // ReLU + saturate to [0, QMAX]
  if (v < 0) v = 0; else if (v > QMAX) v = QMAX;
  return (int8_t)v;
}

// Classify verification sample s. chan_ptr points at sample s's first active channel
// in VS_CHAN; it is advanced past this sample's events. Returns the predicted class.
static int classify(int s, const uint8_t **chan_ptr) {
  const uint8_t *cp = *chan_ptr;

  // --- reconstruct the binary input from the sparse (count, channel) lists ---
  for (int c = 0; c < C_IN; c++)
    for (int t = 0; t < T_IN; t++) xin[c][t] = 0;
  for (int t = 0; t < T_IN; t++) {
    uint16_t nc = VS_TCOUNT[s * T_IN + t];
    for (uint16_t e = 0; e < nc; e++) xin[*cp++][t] = 1;   // active channel -> 1
  }
  *chan_ptr = cp;

  // --- conv1 (C_IN->C1, k=KSZ, pad=PAD) + ReLU + maxpool2 --------------------
  for (int oc = 0; oc < C1; oc++) {
    const int8_t *w = CONV1_W[oc];
    for (int t = 0; t < T_IN; t++) {
      int32_t acc = CONV1_B[oc];
      for (int ic = 0; ic < C_IN; ic++) {
        const int8_t *xr = xin[ic];
        int base = ic * KSZ;
        for (int j = 0; j < KSZ; j++) {
          int p = t + j - PAD;
          if (p >= 0 && p < T_IN) acc += (int32_t)w[base + j] * (int32_t)xr[p];
        }
      }
      a1[oc][t] = relu8(requant(acc, M1_M0[oc], M1_SH[oc]));
    }
    for (int t2 = 0; t2 < T1; t2++) {          // maxpool window 2
      int8_t v0 = a1[oc][2 * t2], v1 = a1[oc][2 * t2 + 1];
      a1p[oc][t2] = v0 > v1 ? v0 : v1;
    }
  }

  // --- conv2 (C1->C2, k=KSZ, pad=PAD) + ReLU + maxpool2 ---------------------
  for (int oc = 0; oc < C2; oc++) {
    const int8_t *w = CONV2_W[oc];
    for (int t = 0; t < T1; t++) {
      int32_t acc = CONV2_B[oc];
      for (int ic = 0; ic < C1; ic++) {
        const int8_t *xr = a1p[ic];
        int base = ic * KSZ;
        for (int j = 0; j < KSZ; j++) {
          int p = t + j - PAD;
          if (p >= 0 && p < T1) acc += (int32_t)w[base + j] * (int32_t)xr[p];
        }
      }
      a2[oc][t] = relu8(requant(acc, M2_M0[oc], M2_SH[oc]));
    }
    for (int t2 = 0; t2 < T2; t2++) {
      int8_t v0 = a2[oc][2 * t2], v1 = a2[oc][2 * t2 + 1];
      a2p[oc][t2] = v0 > v1 ? v0 : v1;
    }
  }

  // --- fc1 (flatten channel-major: index oc*T2 + t) + ReLU ------------------
  for (int o = 0; o < FC1_OUT; o++) {
    const int8_t *w = FC1_W[o];
    int32_t acc = FC1_B[o];
    for (int oc = 0; oc < C2; oc++) {
      const int8_t *xr = a2p[oc];
      int base = oc * T2;
      for (int t = 0; t < T2; t++) acc += (int32_t)w[base + t] * (int32_t)xr[t];
    }
    a3[o] = relu8(requant(acc, M3_M0[o], M3_SH[o]));
  }

  // --- fc2 -> int32 scores (common scale S4), argmax ------------------------
  for (int o = 0; o < N_CLASSES; o++) {
    const int8_t *w = FC2_W[o];
    int32_t acc = FC2_B[o];
    for (int i = 0; i < FC1_OUT; i++) acc += (int32_t)w[i] * (int32_t)a3[i];
    logits[o] = requant(acc, M4_M0[o], M4_SH[o]);
  }
  int pred = 0;
  for (int k = 1; k < N_CLASSES; k++)
    if (logits[k] > logits[pred]) pred = k;
  return pred;
}

// Run one full pass over all NV embedded samples; returns a checksum of predictions.
static uint32_t run_pass() {
  const uint8_t *cp = VS_CHAN;
  uint32_t chk = 0;
  for (int s = 0; s < NV; s++) chk += (uint32_t)classify(s, &cp);
  return chk;
}

void setup() {
  Serial.begin(115200);
  delay(3000);
  pinMode(MARKER_PIN, OUTPUT);
  digitalWrite(MARKER_PIN, LOW);

  Serial.println("=== CNN DUT (int8, separate-host power rig) ===");
  Serial.print("DEVICE="); Serial.println(DUT_NAME);
  Serial.println("MODEL=int8-CNN");
  Serial.print("NV="); Serial.print(NV);
  Serial.print(" C_IN="); Serial.print(C_IN);
  Serial.print(" T_IN="); Serial.print(T_IN);
  Serial.print(" K="); Serial.println(N_CLASSES);

  // ---------- PHASE 1: fidelity (marker LOW) ----------
  const uint8_t *cp = VS_CHAN;
  int agree = 0;
  for (int s = 0; s < NV; s++) {
    int pred = classify(s, &cp);
    if (pred == VS_REF_PRED[s]) agree++;
  }
  Serial.print("FIDELITY agree="); Serial.print(agree);
  Serial.print("/"); Serial.print(NV);
  Serial.print(" pct="); Serial.println(100.0f * agree / NV, 1);

  // ---------- PHASE 2: latency (marker HIGH during the timed region) ----------
  uint32_t chk = 0;
  digitalWrite(MARKER_PIN, HIGH);
  uint32_t t0 = micros();
  for (int r = 0; r < REPS_TIMING; r++) chk += run_pass();
  uint32_t elapsed_us = micros() - t0;
  digitalWrite(MARKER_PIN, LOW);
  g_sink += chk;
  uint32_t n_inf = (uint32_t)REPS_TIMING * NV;
  float latency_ms = (float)elapsed_us / 1000.0f / n_inf;

  Serial.print("TIMING latency_ms="); Serial.println(latency_ms, 4);
  Serial.println("READY_FOR_POWER");   // supermini may now capture idle/active windows
}

// Repeating idle / active cycle so the separate meter can average many windows.
void loop() {
  digitalWrite(MARKER_PIN, LOW);                       // ---- idle window ----
  delay(IDLE_MS);

  digitalWrite(MARKER_PIN, HIGH);                      // ---- active window ----
  uint32_t t0 = millis();
  uint32_t chk = 0;
  while (millis() - t0 < ACTIVE_MS) chk += run_pass();
  g_sink += chk;                                        // defeat dead-code elimination
  digitalWrite(MARKER_PIN, LOW);
}
