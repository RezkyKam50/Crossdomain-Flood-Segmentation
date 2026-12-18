**Table 11 In-Sample Validation (Flood IoU: Mean ± Std Across 5 Seeds)**

| Tversky (α, β, γ) | U-Net | Prithvi | Prithvi U-Net |
|---|---|---|---|
| **S1 (0.3, 0.7, 1.0)** | 0.8156 ± 0.0163<br>(min 0.7881) | 0.7449 ± 0.0074<br>(min 0.7354) | 0.8227 ± 0.0030<br>(min 0.8200) |
| **S2 (0.3, 0.7, 0.75)** | 0.8166 ± 0.0149<br>(min 0.7944) | 0.7435 ± 0.0069<br>(min 0.7349) | 0.8211 ± 0.0090<br>(min 0.8059) |
| **S3 (0.3, 0.7, 2.0)** | 0.8114 ± 0.0166<br>(min 0.7903) | 0.7462 ± 0.0048<br>(min 0.7413) | 0.8208 ± 0.0068<br>(min 0.8101) |
| **S4 (0.5, 0.5, 1.0)** | **0.8187 ± 0.0199<br>(min 0.7867)** | **0.7481 ± 0.0058<br>(min 0.7418)** | **0.8268 ± 0.0093<br>(min 0.8129)** |
| **S5 (0.7, 0.3, 1.0)** | 0.7806 ± 0.0175<br>(min 0.7538) | 0.7471 ± 0.0080<br>(min 0.7350) | 0.7960 ± 0.0250<br>(min 0.7721) |

Values are mean ± std over seeds (sample std, ddof=1) with the minimum seed in brackets; best mean per model column in bold.
