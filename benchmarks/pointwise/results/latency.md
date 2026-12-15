# Archived latency and numerical error

| Backend | Mode | 512 → 2048 (ms) | 2048 → 512 (ms) | Relative speed | Relative RMSE (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| P-Run | FP32 | 0.668 | 0.535 | 1.00× | 3.19197e-05 / 7.37255e-05 |
| GGML | FP32 | 0.546 | 0.589 | 1.06× | 8.21413e-06 / 2.09904e-05 |
| XNNPACK | FP32 | 1.228 | 1.947 | 0.38× | 3.4078e-05 / 7.46258e-05 |
| P-Run | W4A8 | 0.266 | 0.270 | 1.00× | 3.8007 / 5.05647 |
| GGML | Q4_0 + Q8_0 (CPU_REPACK) | 0.599 | 0.585 | 0.45× | 3.66336 / 5.25871 |
| XNNPACK | Per-channel INT4 + dynamic A8 | 0.335 | 0.454 | 0.68× | 6.82577 / 17.7339 |

Median of three 20-call medians after five warm-up calls per series. Relative speed uses the sum of the two latencies against P-Run in the same precision class. Relative RMSE is ordered 512 → 2048 / 2048 → 512. See [the methodology](../README.md) and [raw results](raw.json).
