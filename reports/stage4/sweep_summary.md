# Stage 4 Sweep Summary

| model | runs | val_acc (mean +/- std) | val_macro_f1 (mean +/- std) | params | onnx_mb | lat_med_ms | lat_p95_ms | rss_mb | sec/epoch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| efficientnet_b0.ra_in1k | 1 | 0.9962 +/- n/a | 0.9939 +/- n/a | 4056226 | 15.873 | 17.247 | 18.903 | 132.38 | 154.68 |
| mobilenetv3_large_100.ra_in1k | 1 | 0.9966 +/- n/a | 0.9942 +/- n/a | 4250710 | 16.461 | 8.073 | 9.243 | 125.75 | 139.74 |
| mobilenetv3_small_100.lamb_in1k | 1 | 0.9963 +/- n/a | 0.9944 +/- n/a | 1556806 | 6.17 | 2.791 | 3.187 | 94.75 | 141.92 |

## Selection Result

Selected 'mobilenetv3_small_100.lamb_in1k': val_macro_f1_mean=0.994400 (within 0.005 of best 0.994400), rss_mb=94.75 <= 200.0, lowest latency_median_ms=2.791 ms (onnx_mb=6.17 MB). Deployed checkpoint: seed 42.
