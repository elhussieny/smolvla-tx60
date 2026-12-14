| condition | change | success | 95% CI | mean time (successes) |
|---|---|---|---|---|
| nominal | training distribution | 30/30 (100 %) | 89-100 % | 6.70 s |
| pos_ood | part offset 50-80 mm (training: <= 50 mm) | 25/30 (83 %) | 66-93 % | 6.86 s |
| yaw_ood | part yaw 30-45 deg (training: <= 30 deg) | 30/30 (100 %) | 89-100 % | 6.71 s |
| part_30mm | 30 mm cube (training: 40 mm) | 30/30 (100 %) | 89-100 % | 7.09 s |
| part_50mm | 50 mm cube (training: 40 mm) | 30/30 (100 %) | 89-100 % | 6.73 s |
| bin_shift | bin moved 100 mm in +y | 0/30 (0 %) | 0-11 % | - |
| light_dim | all lights x0.45 | 29/30 (97 %) | 83-99 % | 6.56 s |
| light_bright | all lights x1.6 | 30/30 (100 %) | 89-100 % | 6.70 s |
| light_side | main light from the side (shadows move) | 24/30 (80 %) | 63-90 % | 6.92 s |
| part_green | green part (training: red) | 30/30 (100 %) | 89-100 % | 7.06 s |
| table_dark | dark table top | 29/30 (97 %) | 83-99 % | 6.66 s |
| cam_shift | front camera moved 3 cm (x, y, -z) and turned 3 deg | 19/30 (63 %) | 46-78 % | 7.19 s |
| distractors | 2 extra cubes (yellow, green) on the table | 15/30 (50 %) | 33-67 % | 7.27 s |
