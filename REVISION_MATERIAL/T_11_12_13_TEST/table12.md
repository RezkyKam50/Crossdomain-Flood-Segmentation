**Table 12 Out-of-Sample Bolivia Test (Flood IoU: Mean ± Std Across 5 Seeds)**

| Tversky (α, β, γ) | U-Net | Prithvi | Prithvi U-Net |
|---|---|---|---|
| **S1 (0.3, 0.7, 1.0)** | 0.7765 ± 0.0185<br>(min 0.7489) | 0.7410 ± 0.0106<br>(min 0.7262) | 0.7851 ± 0.0101<br>(min 0.7736) |
| **S2 (0.3, 0.7, 0.75)** | **0.7832 ± 0.0080<br>(min 0.7708)** | 0.7413 ± 0.0092<br>(min 0.7262) | **0.7857 ± 0.0132<br>(min 0.7728)** |
| **S3 (0.3, 0.7, 2.0)** | 0.7731 ± 0.0365<br>(min 0.7107) | 0.7435 ± 0.0062<br>(min 0.7349) | 0.7800 ± 0.0169<br>(min 0.7573) |
| **S4 (0.5, 0.5, 1.0)** | 0.7562 ± 0.0233<br>(min 0.7314) | **0.7458 ± 0.0066<br>(min 0.7369)** | 0.7629 ± 0.0271<br>(min 0.7374) |
| **S5 (0.7, 0.3, 1.0)** | 0.7075 ± 0.0511<br>(min 0.6471) | 0.7436 ± 0.0087<br>(min 0.7316) | 0.7052 ± 0.0634<br>(min 0.6002) |

Values are mean ± std over seeds (sample std, ddof=1) with the minimum seed in brackets; best mean per model column in bold.
