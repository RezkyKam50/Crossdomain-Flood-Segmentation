**Table 11 In-Sample Test (Flood IoU: Mean ± Std Across 5 Seeds)**

| Tversky (α, β, γ) | U-Net | Prithvi | Prithvi U-Net |
|---|---|---|---|
| **S1 (0.3, 0.7, 1.0)** | **0.8242 ± 0.0103<br>(min 0.8095)** | 0.7559 ± 0.0106<br>(min 0.7408) | **0.8171 ± 0.0065<br>(min 0.8116)** |
| **S2 (0.3, 0.7, 0.75)** | 0.8186 ± 0.0097<br>(min 0.8125) | 0.7571 ± 0.0129<br>(min 0.7378) | 0.8138 ± 0.0026<br>(min 0.8107) |
| **S3 (0.3, 0.7, 2.0)** | 0.8068 ± 0.0055<br>(min 0.7988) | 0.7573 ± 0.0100<br>(min 0.7425) | 0.8148 ± 0.0091<br>(min 0.8076) |
| **S4 (0.5, 0.5, 1.0)** | 0.8153 ± 0.0140<br>(min 0.8051) | **0.7612 ± 0.0102<br>(min 0.7464)** | 0.8168 ± 0.0077<br>(min 0.8089) |
| **S5 (0.7, 0.3, 1.0)** | 0.7948 ± 0.0151<br>(min 0.7694) | 0.7585 ± 0.0095<br>(min 0.7472) | 0.7964 ± 0.0116<br>(min 0.7825) |

Values are mean ± std over seeds (sample std, ddof=1) with the minimum seed in brackets; best mean per model column in bold.
