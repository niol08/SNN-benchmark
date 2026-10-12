/*
 * test_snn8_port.c -- host-side bit-exactness check for the int8 SNN firmware port.
 *
 * Same idea as test_cnn_port.c: the on-device fidelity gate is "does the C integer
 * LIF reproduce the numpy reference's predictions (VS_REF_PRED, baked into
 * model_snn8.h by export_snn_int8.py)?". We run that exact gate here with gcc -- no
 * Arduino toolchain, no board -- so a port bug (int64 vs int32 overflow, shift
 * semantics, leak/threshold/reset order, sparse-input reconstruction) is caught
 * before flashing. The integer logic below is COPIED VERBATIM from the classify()
 * in snn8_dut/snn8_dut.ino; keep them in sync.
 *
 *   cc -O2 -I snn8_dut hardware/test_snn8_port.c -o /tmp/test_snn8 && /tmp/test_snn8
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
  for (int h = 0; h < N_HIDDEN; h++) U[h] = 0;
  for (int k = 0; k < N_CLASSES; k++) { Vout[k] = 0; out_max[k] = -(int64_t)1 << 62; }

  for (int t = 0; t < T_STEPS; t++) {
    for (int h = 0; h < N_HIDDEN; h++) acc1[h] = 0;
    uint16_t nc = VS_TCOUNT[s * T_STEPS + t];
    for (uint16_t e = 0; e < nc; e++) {
      const int8_t *w1row = W1Q[*cp++];
      for (int h = 0; h < N_HIDDEN; h++) acc1[h] += w1row[h];
    }
    for (int h = 0; h < N_HIDDEN; h++)
      U[h] = ((U[h] * BETA_H_Q + Q_HALF) >> QBITS)
             + (int64_t)W1SCALE_Q[h] * acc1[h];
    for (int k = 0; k < N_CLASSES; k++)
      Vout[k] = (Vout[k] * BETA_O_Q + Q_HALF) >> QBITS;
    for (int h = 0; h < N_HIDDEN; h++) {
      if (U[h] >= Q_ONE) {
        (*spikes)++;
        const int8_t *w2row = W2Q[h];
        for (int k = 0; k < N_CLASSES; k++)
          Vout[k] += (int64_t)W2SCALE_Q[k] * w2row[k];
        U[h] = 0;
      }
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
  printf("C int8 SNN port vs numpy reference (VS_REF_PRED): %d/%d = %.1f%%\n",
         agree, NV, 100.0 * agree / NV);
  printf("C int8 SNN port vs true labels (VS_LABEL):        %d/%d = %.1f%%\n",
         correct, NV, 100.0 * correct / NV);
  printf("mean hidden spikes/sample: %.1f\n", (double)spikes / NV);
  printf(agree == NV ? "PASS: C port is bit-exact to the reference.\n"
                     : "FAIL: C port diverges from the reference!\n");
  return agree == NV ? 0 : 1;
}
