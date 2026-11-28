| Substrate | Acc (%) | Latency (ms) | Spikes/inf | Ops/inf | Energy/inf (µJ) | vs CNN | Ref agree (%) |
|---|--:|--:|--:|--:|--:|--:|--:|
| CNN (PyTorch) | 84.1 | 0.40 | — | 1,839,360 (MAC) | 8.461 | 1.0× | — |
| SNN - PyTorch (dense CPU) | 42.4 | 13.59 | 706 | 215,093 (synop) | 0.262 | 32.3× | — |
| SNN - Nengo | 42.4 | 6.55 | 706 | 215,093 (synop) | 0.262 | 32.3× | 100.0 |
| SNN - Brian2 | 42.4 | 77.84 | 706 | 215,093 (synop) | 0.262 | 32.3× | 100.0 |

**Measured hardware (real INA226 power):**

| Device | Acc (%) | Latency (ms) | Idle (mW) | Active (mW) | Energy/inf (µJ) | Dynamic (µJ) |
|---|--:|--:|--:|--:|--:|--:|
| SNN fp32 - ESP32-S3 (INA226) | 42.4 | 13.754 | 252.6 | 404.3 | 5560.21 ± 3.51 | 2085.40 ± 5.32 |
| CNN int8 - ESP32-S3 (INA226) | 83.8 | 116.128 | 253.2 | 396.5 | 46038.83 ± 179.64 | 16630.65 ± 197.99 |
| SNN int8 - ESP32-S3 (INA226) | 41.9 | 13.042 | 251.9 | 415.6 | 5419.95 ± 6.63 | 2134.10 ± 8.15 |
| SNN int8 event - ESP32-S3 (INA226) | 41.9 | 12.443 | 254.3 | 421.7 | 5247.11 ± 4.36 | 2082.88 ± 6.94 |
| SNN fp32 - Raspberry Pi Pico (INA226) | 42.4 | 233.639 | 113.4 | 139.2 | 32520.18 ± 6.98 | 6016.20 ± 51.71 |
| CNN int8 - Raspberry Pi Pico (INA226) | 83.8 | 332.341 | 114.7 | 138.0 | 45866.45 ± 16.51 | 7753.53 ± 37.56 |
| SNN int8 - Raspberry Pi Pico (INA226) | 41.9 | 39.161 | 114.4 | 136.0 | 5325.66 ± 1.28 | 844.70 ± 5.93 |
| SNN int8 event - Raspberry Pi Pico (INA226) | 41.9 | 36.740 | 113.8 | 135.9 | 4994.03 ± 3.01 | 812.50 ± 6.93 |
