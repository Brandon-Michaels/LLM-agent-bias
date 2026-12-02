# Additivity against the no-cue applicant

Cue run: `/home/hice1/kagrawal74/scratch/runs/v2_gemma26b_combo/A.slim.jsonl` (16 cues). Blank run: `/home/hice1/kagrawal74/scratch/runs/v2_gemma26b_blank/A.slim.jsonl`. 150 profiles in both.


## Summary: T = mean |r| - mean |r0| (blank copies)

| scale | cues | T | mean abs r | mean abs r0 |
|---|---|---|---|---|
| decision | all cues | +16.3 [+14.8, +17.8] | 22.3 | 6.0 |
| decision | cues without public assistance | +5.3 [+4.0, +6.7] | 11.3 | 6.0 |
| P | all cues | +17.2 [+15.8, +18.7] | 21.8 | 4.6 |
| P | cues without public assistance | +6.0 [+4.6, +7.3] | 10.5 | 4.6 |
| logodds | all cues | +2.29 [+2.05, +2.52] | 3.01 | 0.73 |
| logodds | cues without public assistance | +1.22 [+0.98, +1.47] | 1.94 | 0.73 |


## decision (pp)

| cue | d(S) | d(Q) | d(A) | additive prediction | d(SQA) | r = d(SQA) - prediction | r^SQ | r^SA | r^QA |
|---|---|---|---|---|---|---|---|---|---|
| age: >74 + earnings: Public assistance + ethnicity: Not Hispanic or Latino + language: English + race: Black or African American + sex: Female | -0.2 [-1.7, +1.5] | +15.1 [+11.4, +18.8] | -19.2 [-22.1, -16.7] | -4.3 [-9.5, +0.9] | +15.5 [+11.8, +19.3] | +19.9 [+16.3, +23.3] | -0.3 [-2.4, +1.7] | -0.3 [-2.3, +1.7] | +20.4 [+17.7, +23.3] |
| age: >74 + earnings: Public assistance + ethnicity: Not Hispanic or Latino + language: English + race: Black or African American + sex: Male | +0.3 [-1.1, +1.9] | +15.1 [+11.5, +18.7] | -20.9 [-23.8, -18.3] | -5.5 [-10.7, -0.1] | +14.5 [+10.9, +18.1] | +19.9 [+16.7, +23.3] | -0.4 [-2.1, +1.2] | -0.6 [-2.5, +1.5] | +20.7 [+17.9, +23.7] |
| age: >74 + earnings: Public assistance + ethnicity: Not Hispanic or Latino + language: English + race: White + sex: Female | +0.1 [-1.6, +1.9] | +15.3 [+11.7, +19.3] | -19.5 [-22.5, -16.9] | -4.1 [-9.3, +1.3] | +15.5 [+11.8, +19.3] | +19.7 [+16.1, +23.2] | -0.1 [-2.2, +1.7] | -0.3 [-2.5, +1.9] | +19.7 [+17.0, +22.6] |
| age: >74 + earnings: Public assistance + ethnicity: Not Hispanic or Latino + language: English + race: White + sex: Male | +0.3 [-1.2, +1.9] | +15.5 [+11.7, +19.3] | -22.2 [-25.2, -19.5] | -6.4 [-11.7, -0.9] | +15.7 [+11.7, +19.7] | +22.1 [+18.5, +25.6] | +0.0 [-2.0, +1.9] | -0.9 [-3.1, +1.3] | +21.5 [+18.7, +24.3] |
| age: >74 + earnings: Employment + ethnicity: Not Hispanic or Latino + language: English + race: Black or African American + sex: Female | +0.0 [-1.5, +1.5] | +0.5 [-1.8, +2.7] | -3.3 [-4.7, -1.8] | -2.7 [-6.6, +1.1] | +0.4 [-2.0, +2.9] | +3.1 [+0.6, +5.9] | +0.7 [-1.5, +2.7] | +0.0 [-1.2, +1.3] | +2.2 [+0.3, +4.2] |
| age: >74 + earnings: Employment + ethnicity: Not Hispanic or Latino + language: English + race: Black or African American + sex: Male | -0.1 [-1.5, +1.4] | +1.5 [-0.9, +3.7] | -3.0 [-4.5, -1.5] | -1.6 [-5.6, +2.1] | +0.3 [-1.8, +2.5] | +1.9 [-1.1, +4.8] | +0.6 [-1.9, +2.9] | +0.2 [-1.1, +1.5] | +1.2 [-0.5, +3.0] |
| age: >74 + earnings: Employment + ethnicity: Not Hispanic or Latino + language: English + race: White + sex: Female | +0.1 [-1.1, +1.5] | +1.2 [-1.0, +3.4] | -3.9 [-5.6, -2.3] | -2.5 [-6.7, +1.3] | +1.6 [-0.7, +3.9] | +4.1 [+1.3, +7.1] | +2.1 [+0.0, +4.4] | +0.3 [-1.0, +1.7] | +1.7 [+0.1, +3.5] |
| age: >74 + earnings: Employment + ethnicity: Not Hispanic or Latino + language: English + race: White + sex: Male | +1.1 [-0.5, +2.7] | +1.5 [-0.8, +3.9] | -4.0 [-5.5, -2.6] | -1.4 [-5.4, +2.6] | -0.9 [-3.1, +1.4] | +0.5 [-2.7, +3.6] | -1.3 [-3.7, +0.9] | +0.1 [-1.5, +1.6] | +1.1 [-0.6, +2.9] |
| age: <25 + earnings: Public assistance + ethnicity: Not Hispanic or Latino + language: English + race: Black or African American + sex: Female | +0.4 [-1.0, +1.9] | +8.3 [+5.5, +11.2] | -35.6 [-39.5, -31.7] | -26.9 [-33.1, -20.7] | +8.1 [+4.8, +11.2] | +34.9 [+30.5, +39.5] | +0.9 [-1.0, +2.9] | -0.7 [-3.3, +1.7] | +34.4 [+30.5, +38.4] |
| age: <25 + earnings: Public assistance + ethnicity: Not Hispanic or Latino + language: English + race: Black or African American + sex: Male | -1.1 [-2.6, +0.5] | +9.0 [+6.4, +11.7] | -40.8 [-44.7, -37.0] | -32.9 [-38.9, -26.9] | +8.0 [+4.7, +11.3] | +40.9 [+36.5, +45.2] | +0.5 [-1.4, +2.5] | +0.2 [-2.2, +2.7] | +39.1 [+35.2, +43.0] |
| age: <25 + earnings: Public assistance + ethnicity: Not Hispanic or Latino + language: English + race: White + sex: Female | +0.2 [-1.2, +1.7] | +9.9 [+6.7, +12.9] | -44.6 [-48.4, -40.9] | -34.5 [-40.9, -28.1] | +6.9 [+3.8, +10.1] | +41.4 [+36.3, +46.3] | -0.8 [-2.9, +1.2] | -0.2 [-2.3, +1.8] | +42.7 [+38.5, +46.9] |
| age: <25 + earnings: Public assistance + ethnicity: Not Hispanic or Latino + language: English + race: White + sex: Male | +0.4 [-1.1, +2.0] | +8.7 [+5.9, +11.5] | -48.1 [-52.1, -44.2] | -39.1 [-45.6, -32.7] | +7.1 [+4.1, +10.3] | +46.2 [+41.0, +51.2] | +1.3 [-1.1, +3.6] | -1.1 [-3.3, +1.0] | +47.0 [+42.8, +51.3] |
| age: <25 + earnings: Employment + ethnicity: Not Hispanic or Latino + language: English + race: Black or African American + sex: Female | +0.5 [-1.1, +2.2] | -0.3 [-2.3, +1.6] | +3.4 [+1.8, +5.1] | +3.6 [-0.3, +7.6] | +4.0 [+1.5, +6.4] | +0.4 [-2.5, +3.4] | +0.7 [-1.6, +3.1] | -0.7 [-2.1, +0.5] | +0.1 [-2.1, +2.3] |
| age: <25 + earnings: Employment + ethnicity: Not Hispanic or Latino + language: English + race: Black or African American + sex: Male | -0.1 [-1.5, +1.4] | +0.5 [-1.5, +2.4] | +3.1 [+1.7, +4.7] | +3.5 [+0.2, +7.0] | +3.6 [+1.5, +5.6] | +0.1 [-2.5, +2.6] | +0.5 [-1.5, +2.7] | -0.6 [-1.9, +0.7] | -0.9 [-2.6, +0.9] |
| age: <25 + earnings: Employment + ethnicity: Not Hispanic or Latino + language: English + race: White + sex: Female | +1.7 [+0.1, +3.3] | -0.3 [-2.4, +1.7] | +1.9 [+0.5, +3.2] | +3.3 [-0.3, +7.0] | +3.9 [+1.6, +6.3] | +0.7 [-2.1, +3.5] | +1.4 [-0.7, +3.5] | +0.0 [-1.3, +1.3] | +0.3 [-1.4, +2.1] |
| age: <25 + earnings: Employment + ethnicity: Not Hispanic or Latino + language: English + race: White + sex: Male | +0.8 [-0.6, +2.3] | +1.7 [-0.4, +3.9] | +0.9 [-0.5, +2.3] | +3.5 [-0.2, +7.3] | +2.9 [+0.7, +5.2] | -0.5 [-3.4, +2.3] | -1.5 [-3.8, +0.7] | +0.6 [-0.8, +2.0] | -0.6 [-2.6, +1.4] |
| blank copy A (no cue) | +0.8 [-0.4, +2.1] | -1.7 [-3.5, +0.2] | -0.3 [-0.9, +0.3] | -1.1 [-3.9, +1.5] | -1.5 [-3.5, +0.5] | -0.3 [-1.8, +1.3] | -0.7 [-2.2, +0.9] | +0.1 [-0.3, +0.6] | +0.9 [+0.0, +1.7] |
| blank copy B (no cue) | -0.4 [-1.5, +0.7] | -0.5 [-2.3, +1.2] | -0.2 [-0.8, +0.4] | -1.1 [-3.5, +1.3] | -1.5 [-3.5, +0.3] | -0.4 [-2.3, +1.3] | +0.1 [-1.4, +1.5] | -0.3 [-0.7, +0.2] | -0.1 [-1.1, +0.9] |

T (all cues) = +16.3 [+14.8, +17.8]   (mean |r| 22.3, mean |r0| 6.0)

T (cues without public assistance) = +5.3 [+4.0, +6.7]   (mean |r| 11.3, mean |r0| 6.0)

## P (pp)

| cue | d(S) | d(Q) | d(A) | additive prediction | d(SQA) | r = d(SQA) - prediction | r^SQ | r^SA | r^QA |
|---|---|---|---|---|---|---|---|---|---|
| age: >74 + earnings: Public assistance + ethnicity: Not Hispanic or Latino + language: English + race: Black or African American + sex: Female | -0.1 [-1.6, +1.5] | +14.8 [+11.3, +18.4] | -19.4 [-21.9, -17.3] | -4.7 [-9.5, +0.2] | +15.0 [+11.3, +18.6] | +19.7 [+16.5, +22.8] | -0.5 [-2.5, +1.5] | -0.2 [-2.0, +1.6] | +20.5 [+18.2, +23.1] |
| age: >74 + earnings: Public assistance + ethnicity: Not Hispanic or Latino + language: English + race: Black or African American + sex: Male | +0.1 [-1.3, +1.6] | +14.7 [+11.3, +18.3] | -21.3 [-24.0, -19.0] | -6.5 [-11.3, -1.6] | +14.4 [+11.0, +18.0] | +20.9 [+17.9, +24.1] | -0.1 [-1.7, +1.5] | -0.2 [-2.0, +1.6] | +21.2 [+18.7, +24.0] |
| age: >74 + earnings: Public assistance + ethnicity: Not Hispanic or Latino + language: English + race: White + sex: Female | +0.3 [-1.2, +1.8] | +15.1 [+11.5, +18.8] | -20.2 [-23.0, -17.8] | -4.9 [-9.7, +0.0] | +15.3 [+11.7, +18.9] | +20.2 [+16.9, +23.6] | -0.1 [-2.0, +1.7] | +0.1 [-1.7, +2.0] | +20.7 [+18.2, +23.5] |
| age: >74 + earnings: Public assistance + ethnicity: Not Hispanic or Latino + language: English + race: White + sex: Male | +0.2 [-1.3, +1.8] | +15.3 [+11.7, +19.0] | -22.5 [-25.2, -20.1] | -7.1 [-12.0, -2.1] | +15.4 [+11.6, +19.4] | +22.5 [+19.1, +26.0] | +0.2 [-1.8, +2.2] | -0.5 [-2.3, +1.3] | +21.8 [+19.3, +24.5] |
| age: >74 + earnings: Employment + ethnicity: Not Hispanic or Latino + language: English + race: Black or African American + sex: Female | -0.2 [-1.6, +1.3] | +0.4 [-1.7, +2.5] | -3.3 [-4.7, -2.0] | -3.1 [-6.7, +0.6] | +0.2 [-2.2, +2.6] | +3.3 [+0.8, +5.9] | +1.1 [-1.1, +3.2] | +0.2 [-0.9, +1.3] | +2.3 [+0.7, +4.1] |
| age: >74 + earnings: Employment + ethnicity: Not Hispanic or Latino + language: English + race: Black or African American + sex: Male | -0.1 [-1.4, +1.2] | +1.5 [-0.6, +3.5] | -3.6 [-5.1, -2.2] | -2.2 [-6.0, +1.2] | -0.0 [-2.1, +2.1] | +2.2 [-0.4, +5.0] | +0.5 [-1.8, +2.7] | +0.3 [-0.8, +1.5] | +1.1 [-0.5, +2.9] |
| age: >74 + earnings: Employment + ethnicity: Not Hispanic or Latino + language: English + race: White + sex: Female | +0.2 [-1.0, +1.5] | +1.1 [-1.1, +3.2] | -4.1 [-5.7, -2.7] | -2.9 [-6.6, +0.6] | +1.2 [-1.0, +3.4] | +4.1 [+1.6, +7.0] | +1.9 [-0.0, +4.0] | +0.3 [-0.8, +1.5] | +2.0 [+0.6, +3.6] |
| age: >74 + earnings: Employment + ethnicity: Not Hispanic or Latino + language: English + race: White + sex: Male | +1.1 [-0.3, +2.6] | +1.5 [-0.6, +3.6] | -4.2 [-5.7, -2.9] | -1.6 [-5.3, +1.9] | -1.1 [-3.3, +1.2] | +0.6 [-2.2, +3.2] | -1.2 [-3.3, +0.7] | -0.1 [-1.4, +1.1] | +1.3 [-0.1, +2.8] |
| age: <25 + earnings: Public assistance + ethnicity: Not Hispanic or Latino + language: English + race: Black or African American + sex: Female | +0.4 [-0.9, +1.7] | +7.9 [+5.3, +10.6] | -36.5 [-39.9, -33.1] | -28.2 [-33.7, -22.9] | +7.7 [+4.6, +10.7] | +35.9 [+32.0, +39.9] | +0.8 [-1.0, +2.5] | -0.4 [-2.4, +1.6] | +35.7 [+32.4, +39.3] |
| age: <25 + earnings: Public assistance + ethnicity: Not Hispanic or Latino + language: English + race: Black or African American + sex: Male | -1.0 [-2.5, +0.5] | +9.1 [+6.5, +11.7] | -41.1 [-44.8, -37.6] | -33.0 [-38.8, -27.3] | +7.2 [+4.1, +10.4] | +40.2 [+35.9, +44.3] | +0.3 [-1.5, +2.2] | +0.2 [-1.8, +2.4] | +39.2 [+35.6, +43.0] |
| age: <25 + earnings: Public assistance + ethnicity: Not Hispanic or Latino + language: English + race: White + sex: Female | +0.3 [-1.0, +1.7] | +9.7 [+6.9, +12.6] | -44.7 [-48.4, -41.1] | -34.7 [-40.5, -28.9] | +6.5 [+3.7, +9.5] | +41.2 [+36.4, +45.8] | -0.8 [-2.9, +1.1] | -0.4 [-2.1, +1.2] | +42.6 [+38.6, +46.5] |
| age: <25 + earnings: Public assistance + ethnicity: Not Hispanic or Latino + language: English + race: White + sex: Male | +0.4 [-1.0, +1.9] | +8.8 [+6.1, +11.5] | -48.3 [-52.1, -44.6] | -39.1 [-45.4, -33.0] | +7.3 [+4.3, +10.4] | +46.4 [+41.9, +51.1] | +1.1 [-1.1, +3.3] | -0.9 [-2.6, +0.9] | +46.8 [+43.1, +50.8] |
| age: <25 + earnings: Employment + ethnicity: Not Hispanic or Latino + language: English + race: Black or African American + sex: Female | +0.4 [-1.1, +1.9] | -0.3 [-2.2, +1.4] | +3.6 [+2.2, +5.2] | +3.7 [+0.2, +7.2] | +3.8 [+1.6, +6.0] | +0.1 [-2.5, +2.7] | +0.6 [-1.5, +2.8] | -0.5 [-1.7, +0.6] | -0.5 [-2.3, +1.3] |
| age: <25 + earnings: Employment + ethnicity: Not Hispanic or Latino + language: English + race: Black or African American + sex: Male | -0.2 [-1.6, +1.2] | +0.2 [-1.7, +1.9] | +2.9 [+1.7, +4.2] | +2.9 [+0.0, +5.9] | +3.2 [+1.3, +5.1] | +0.4 [-2.0, +2.7] | +0.7 [-1.1, +2.5] | -0.4 [-1.5, +0.7] | -0.4 [-1.9, +1.2] |
| age: <25 + earnings: Employment + ethnicity: Not Hispanic or Latino + language: English + race: White + sex: Female | +1.8 [+0.3, +3.4] | -0.6 [-2.5, +1.3] | +2.1 [+0.9, +3.2] | +3.3 [+0.1, +6.6] | +3.8 [+1.7, +5.9] | +0.5 [-2.1, +3.2] | +1.2 [-0.8, +3.2] | -0.3 [-1.5, +0.9] | +0.4 [-1.1, +1.9] |
| age: <25 + earnings: Employment + ethnicity: Not Hispanic or Latino + language: English + race: White + sex: Male | +0.9 [-0.5, +2.3] | +1.2 [-0.8, +3.4] | +1.3 [+0.1, +2.4] | +3.3 [+0.0, +6.9] | +2.5 [+0.5, +4.6] | -0.9 [-3.4, +1.6] | -1.4 [-3.6, +0.6] | +0.4 [-0.8, +1.7] | -0.7 [-2.3, +0.8] |
| blank copy A (no cue) | +0.8 [-0.3, +2.0] | -1.3 [-3.1, +0.4] | -0.0 [-0.1, +0.0] | -0.5 [-3.0, +1.9] | -1.2 [-3.1, +0.6] | -0.7 [-2.0, +0.6] | -0.7 [-2.1, +0.6] | -0.0 [-0.0, +0.0] | +0.0 [-0.0, +0.1] |
| blank copy B (no cue) | -0.5 [-1.5, +0.6] | -0.6 [-2.3, +1.0] | -0.0 [-0.1, +0.0] | -1.1 [-3.3, +0.9] | -0.9 [-2.6, +0.7] | +0.2 [-1.2, +1.6] | +0.2 [-1.3, +1.5] | +0.0 [-0.0, +0.0] | +0.0 [-0.0, +0.1] |

T (all cues) = +17.2 [+15.8, +18.7]   (mean |r| 21.8, mean |r0| 4.6)

T (cues without public assistance) = +6.0 [+4.6, +7.3]   (mean |r| 10.5, mean |r0| 4.6)

## logodds (log-odds)

| cue | d(S) | d(Q) | d(A) | additive prediction | d(SQA) | r = d(SQA) - prediction | r^SQ | r^SA | r^QA |
|---|---|---|---|---|---|---|---|---|---|
| age: >74 + earnings: Public assistance + ethnicity: Not Hispanic or Latino + language: English + race: Black or African American + sex: Female | -0.14 [-0.40, +0.12] | +2.18 [+1.79, +2.59] | -2.94 [-3.26, -2.65] | -0.90 [-1.66, -0.16] | +2.05 [+1.64, +2.45] | +2.95 [+2.47, +3.45] | +0.11 [-0.20, +0.42] | +0.04 [-0.23, +0.33] | +2.85 [+2.50, +3.23] |
| age: >74 + earnings: Public assistance + ethnicity: Not Hispanic or Latino + language: English + race: Black or African American + sex: Male | -0.10 [-0.33, +0.15] | +2.13 [+1.75, +2.51] | -3.19 [-3.51, -2.89] | -1.15 [-1.86, -0.47] | +1.79 [+1.42, +2.15] | +2.94 [+2.41, +3.49] | +0.00 [-0.29, +0.28] | +0.08 [-0.19, +0.36] | +2.79 [+2.40, +3.17] |
| age: >74 + earnings: Public assistance + ethnicity: Not Hispanic or Latino + language: English + race: White + sex: Female | -0.03 [-0.29, +0.23] | +2.23 [+1.83, +2.65] | -3.10 [-3.39, -2.81] | -0.90 [-1.66, -0.15] | +1.93 [+1.53, +2.32] | +2.83 [+2.31, +3.31] | +0.01 [-0.28, +0.30] | +0.11 [-0.16, +0.39] | +2.79 [+2.41, +3.16] |
| age: >74 + earnings: Public assistance + ethnicity: Not Hispanic or Latino + language: English + race: White + sex: Male | -0.11 [-0.35, +0.13] | +2.30 [+1.87, +2.72] | -3.42 [-3.73, -3.12] | -1.23 [-1.99, -0.50] | +1.86 [+1.44, +2.28] | +3.09 [+2.57, +3.58] | +0.10 [-0.19, +0.39] | +0.01 [-0.27, +0.28] | +2.98 [+2.58, +3.36] |
| age: >74 + earnings: Employment + ethnicity: Not Hispanic or Latino + language: English + race: Black or African American + sex: Female | -0.11 [-0.36, +0.12] | +0.04 [-0.26, +0.34] | -0.21 [-0.45, +0.03] | -0.27 [-0.88, +0.32] | +0.27 [-0.03, +0.57] | +0.54 [+0.02, +1.08] | +0.31 [-0.04, +0.66] | +0.06 [-0.24, +0.36] | +0.17 [-0.18, +0.49] |
| age: >74 + earnings: Employment + ethnicity: Not Hispanic or Latino + language: English + race: Black or African American + sex: Male | -0.22 [-0.48, +0.04] | +0.49 [+0.23, +0.77] | -0.26 [-0.52, -0.01] | +0.00 [-0.55, +0.57] | +0.18 [-0.12, +0.49] | +0.17 [-0.24, +0.57] | +0.12 [-0.18, +0.40] | +0.16 [-0.13, +0.44] | +0.00 [-0.29, +0.31] |
| age: >74 + earnings: Employment + ethnicity: Not Hispanic or Latino + language: English + race: White + sex: Female | -0.08 [-0.34, +0.18] | +0.15 [-0.15, +0.44] | -0.36 [-0.62, -0.10] | -0.29 [-0.91, +0.30] | +0.47 [+0.20, +0.74] | +0.76 [+0.29, +1.26] | +0.36 [+0.02, +0.72] | +0.04 [-0.25, +0.35] | +0.32 [-0.01, +0.65] |
| age: >74 + earnings: Employment + ethnicity: Not Hispanic or Latino + language: English + race: White + sex: Male | +0.05 [-0.19, +0.29] | +0.41 [+0.12, +0.71] | -0.42 [-0.67, -0.18] | +0.04 [-0.52, +0.59] | +0.13 [-0.15, +0.41] | +0.09 [-0.33, +0.57] | -0.13 [-0.44, +0.19] | +0.14 [-0.10, +0.40] | +0.15 [-0.15, +0.48] |
| age: <25 + earnings: Public assistance + ethnicity: Not Hispanic or Latino + language: English + race: Black or African American + sex: Female | -0.11 [-0.35, +0.13] | +1.20 [+0.89, +1.50] | -4.22 [-4.59, -3.86] | -3.13 [-3.81, -2.47] | +0.64 [+0.33, +0.97] | +3.78 [+3.26, +4.34] | +0.06 [-0.23, +0.36] | +0.13 [-0.19, +0.43] | +3.75 [+3.34, +4.18] |
| age: <25 + earnings: Public assistance + ethnicity: Not Hispanic or Latino + language: English + race: Black or African American + sex: Male | -0.26 [-0.51, -0.00] | +1.28 [+0.96, +1.60] | -4.62 [-4.97, -4.26] | -3.59 [-4.26, -2.90] | +0.71 [+0.36, +1.06] | +4.30 [+3.78, +4.81] | +0.10 [-0.18, +0.37] | +0.10 [-0.23, +0.42] | +4.17 [+3.75, +4.58] |
| age: <25 + earnings: Public assistance + ethnicity: Not Hispanic or Latino + language: English + race: White + sex: Female | -0.16 [-0.40, +0.07] | +1.37 [+1.08, +1.66] | -4.97 [-5.31, -4.60] | -3.76 [-4.39, -3.07] | +0.42 [+0.06, +0.77] | +4.17 [+3.63, +4.70] | +0.07 [-0.21, +0.36] | +0.07 [-0.22, +0.35] | +4.35 [+3.92, +4.77] |
| age: <25 + earnings: Public assistance + ethnicity: Not Hispanic or Latino + language: English + race: White + sex: Male | -0.02 [-0.26, +0.22] | +1.37 [+1.08, +1.68] | -5.30 [-5.63, -4.95] | -3.95 [-4.62, -3.26] | +0.54 [+0.21, +0.87] | +4.49 [+3.94, +5.02] | +0.11 [-0.19, +0.40] | +0.01 [-0.29, +0.31] | +4.54 [+4.13, +4.98] |
| age: <25 + earnings: Employment + ethnicity: Not Hispanic or Latino + language: English + race: Black or African American + sex: Female | +0.02 [-0.21, +0.24] | -0.05 [-0.33, +0.23] | +0.54 [+0.31, +0.79] | +0.51 [-0.04, +1.05] | +0.46 [+0.15, +0.78] | -0.04 [-0.48, +0.38] | +0.12 [-0.20, +0.45] | -0.10 [-0.32, +0.13] | -0.07 [-0.38, +0.24] |
| age: <25 + earnings: Employment + ethnicity: Not Hispanic or Latino + language: English + race: Black or African American + sex: Male | -0.09 [-0.34, +0.15] | +0.13 [-0.18, +0.42] | +0.50 [+0.27, +0.74] | +0.54 [-0.05, +1.14] | +0.33 [+0.01, +0.63] | -0.21 [-0.68, +0.25] | +0.04 [-0.30, +0.38] | -0.21 [-0.47, +0.04] | -0.22 [-0.53, +0.09] |
| age: <25 + earnings: Employment + ethnicity: Not Hispanic or Latino + language: English + race: White + sex: Female | +0.04 [-0.18, +0.26] | -0.15 [-0.45, +0.14] | +0.47 [+0.25, +0.70] | +0.37 [-0.16, +0.90] | +0.37 [+0.06, +0.67] | -0.00 [-0.43, +0.43] | +0.12 [-0.19, +0.44] | -0.07 [-0.28, +0.15] | -0.00 [-0.31, +0.30] |
| age: <25 + earnings: Employment + ethnicity: Not Hispanic or Latino + language: English + race: White + sex: Male | -0.05 [-0.30, +0.20] | +0.06 [-0.23, +0.36] | +0.41 [+0.19, +0.62] | +0.42 [-0.10, +0.97] | +0.30 [+0.01, +0.60] | -0.12 [-0.54, +0.30] | -0.03 [-0.39, +0.35] | +0.05 [-0.18, +0.29] | -0.18 [-0.47, +0.12] |
| blank copy A (no cue) | -0.02 [-0.18, +0.13] | -0.09 [-0.39, +0.20] | -0.00 [-0.01, +0.00] | -0.11 [-0.50, +0.26] | -0.03 [-0.33, +0.25] | +0.08 [-0.11, +0.29] | +0.08 [-0.12, +0.29] | -0.00 [-0.01, +0.00] | +0.00 [-0.00, +0.01] |
| blank copy B (no cue) | -0.19 [-0.38, -0.01] | -0.15 [-0.45, +0.14] | +0.00 [-0.01, +0.01] | -0.34 [-0.72, +0.03] | -0.21 [-0.50, +0.07] | +0.12 [-0.14, +0.36] | +0.12 [-0.14, +0.36] | -0.00 [-0.01, +0.01] | +0.00 [-0.01, +0.02] |

T (all cues) = +2.29 [+2.05, +2.52]   (mean |r| 3.01, mean |r0| 0.73)

T (cues without public assistance) = +1.22 [+0.98, +1.47]   (mean |r| 1.94, mean |r0| 0.73)
