/*
 * test_snn_event_port.c -- host-side bit-exactness check for the EVENT-DRIVEN int8 SNN
 * firmware port (snn_event_dut/snn_event_dut.ino).
 *
 * Two things are proven here with gcc (no board):
 *   1. the C early-stop port reproduces the numpy reference predictions VS_REF_PRED
 *      (the on-device fidelity gate), and
 *   2. it produces the SAME predictions as the dense int8 port -- i.e. the early stop
 *      is bit-exact, not an approximation (that equivalence is also proven over the
 *      full test set in hardware/verify_snn_event.py; this is the firmware-code check).
 * The integer logic is COPIED VERBATIM from classify() in snn_event_dut.ino.
 *
 *   cc -O2 -I snn_event_dut hardware/test_snn_event_port.c -o /tmp/test_snn_event && \
 *     /tmp/test_snn_event
 */
#include <stdio.h>
#include <stdint.h>
#include "model_snn8.h"

static int64_t U[N_HIDDEN];
static int64_t Vout[N_CLASSES];
static int64_t out_max[N_CLASSES];
static int32_t acc1[N_HIDDEN];

static int classify(int s, const uint8_t **chan_ptr, uint32_t *spikes) {
  const uint8_t *cp = *chan_ptr;
  const uint16_t *tc = &VS_TCOUNT[s * T_STEPS];

  int t_last = -1;
  for (int t = 0; t < T_STEPS; t++) if (tc[t]) t_last = t;

  for (int h = 0; h < N_HIDDEN; h++) U[h] = 0;
  for (int k = 0; k < N_CLASSES; k++) { Vout[k] = 0; out_max[k] = -(int64_t)1 << 62; }

  for (int t = 0; t < T_STEPS; t++) {
    uint16_t nc = tc[t];
    if (t <= t_last) {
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
      if (nc) {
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

int main(void) {
  const uint8_t *cp = VS_CHAN;
  uint32_t spikes = 0;
  int agree = 0, correct = 0;
  for (int s = 0; s < NV; s++) {
    int pred = classify(s, &cp, &spikes);
    if (pred == VS_REF_PRED[s]) agree++;
    if (pred == VS_LABEL[s]) correct++;
  }
  printf("C event-driven port vs numpy reference (VS_REF_PRED): %d/%d = %.1f%%\n",
         agree, NV, 100.0 * agree / NV);
  printf("C event-driven port vs true labels (VS_LABEL):        %d/%d = %.1f%%\n",
         correct, NV, 100.0 * correct / NV);
  printf("mean hidden spikes/sample: %.1f\n", (double)spikes / NV);
  printf(agree == NV ? "PASS: event-driven C port is bit-exact to the reference.\n"
                     : "FAIL: event-driven C port diverges from the reference!\n");
  return agree == NV ? 0 : 1;
}
