**Summary: best loss per model for every AOI / satellite (ranked by mean Avg IoU over seeds)**

| AOI | Satellite | Images | Valid pixels | Flood % | U-Net: best loss (Avg IoU ± std | Flood IoU) | Prithvi: best loss (Avg IoU ± std | Flood IoU) | Prithvi U-Net: best loss (Avg IoU ± std | Flood IoU) |
|---|---|---|---|---|---|---|---|
| 01 | Pleiades-1A-1B | 5 | 152,202 | 14.74 | Tversky: 0.8597 ± 0.0210 | 0.7595 | Tversky: 0.9184 ± 0.0034 | 0.8622 | Tversky: 0.8663 ± 0.0114 | 0.7710 |
| 02 | PlanetScope | 17 | 672,385 | 26.11 | Tversky: 0.8009 ± 0.0192 | 0.7012 | Dice: 0.8731 ± 0.0028 | 0.8150 | Tversky: 0.8079 ± 0.0067 | 0.7122 |
| 03 | PlanetScope | 32 | 1,120,018 | 13.13 | Tversky: 0.6285 ± 0.0065 | 0.3576 | Dice: 0.6571 ± 0.0025 | 0.4231 | Tversky: 0.6285 ± 0.0060 | 0.3600 |
| 05 | Sentinel-2 | 17 | 642,960 | 0.00 | WCE: 0.5000 ± 0.0000 | 0.0000 | Lovasz: 0.5000 ± 0.0000 | 0.0000 | WCE: 0.5000 ± 0.0000 | 0.0000 |
| 07 | PlanetScope | 6 | 262,385 | 12.16 | Tversky: 0.5774 ± 0.0374 | 0.2497 | Dice: 0.7581 ± 0.0070 | 0.5756 | Tversky: 0.5861 ± 0.0200 | 0.2655 |
