/*
 * test_cnn_port.c -- host-side bit-exactness check for the int8 CNN firmware port.
 *
 * The on-device fidelity gate is simply: does the C integer pipeline reproduce the
 * numpy reference's predictions (VS_REF_PRED, baked into model_cnn.h by export_cnn.py)?
 * We can run that exact gate here with gcc -- no Arduino toolchain, no board -- so a
 * port bug (type overflow, shift semantics, flatten order, pool/pad off-by-one) is
 * caught before flashing. The integer logic below is COPIED VERBATIM from the
 * classify() in cnn_dut/cnn_dut.ino; keep them in sync.
 *
 *   cc -O2 -I cnn_dut hardware/test_cnn_port.c -o /tmp/test_cnn && /tmp/test_cnn
 */
#include <stdio.h>
#include <stdint.h>
#include "model_cnn.h"

static int8_t  xin[C_IN][T_IN];
static int8_t  a1[C1][T_IN];
static int8_t  a1p[C1][T1];
static int8_t  a2[C2][T1];
static int8_t  a2p[C2][T2];
static int8_t  a3[FC1_OUT];
static int32_t logits[N_CLASSES];

static inline int32_t requant(int32_t acc, int32_t M0, int32_t shift) {
  int64_t prod = (int64_t)acc * (int64_t)M0;
  int64_t half = (int64_t)1 << (shift - 1);
  return (int32_t)((prod + half) >> shift);
}
static inline int8_t relu8(int32_t v) {
  if (v < 0) v = 0; else if (v > QMAX) v = QMAX;
  return (int8_t)v;
}

static int classify(int s, const uint8_t **chan_ptr) {
  const uint8_t *cp = *chan_ptr;
  for (int c = 0; c < C_IN; c++)
    for (int t = 0; t < T_IN; t++) xin[c][t] = 0;
  for (int t = 0; t < T_IN; t++) {
    uint16_t nc = VS_TCOUNT[s * T_IN + t];
    for (uint16_t e = 0; e < nc; e++) xin[*cp++][t] = 1;
  }
  *chan_ptr = cp;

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
    for (int t2 = 0; t2 < T1; t2++) {
      int8_t v0 = a1[oc][2 * t2], v1 = a1[oc][2 * t2 + 1];
      a1p[oc][t2] = v0 > v1 ? v0 : v1;
    }
  }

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

int main(void) {
  const uint8_t *cp = VS_CHAN;
  int agree = 0, correct = 0;
  for (int s = 0; s < NV; s++) {
    int pred = classify(s, &cp);
    if (pred == VS_REF_PRED[s]) agree++;
    if (pred == VS_LABEL[s]) correct++;
  }
  printf("C int8 port vs numpy reference (VS_REF_PRED): %d/%d = %.1f%%\n",
         agree, NV, 100.0 * agree / NV);
  printf("C int8 port vs true labels (VS_LABEL):        %d/%d = %.1f%%\n",
         correct, NV, 100.0 * correct / NV);
  printf(agree == NV ? "PASS: C port is bit-exact to the reference.\n"
                     : "FAIL: C port diverges from the reference!\n");
  return agree == NV ? 0 : 1;
}
