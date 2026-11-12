# MLB comp model — walk-forward validation

As-of years: 2012, 2016, 2019, 2022. Outcomes observed through 2026. Eval cohort = every player with ≥50 PA / ≥20 IP in the as-of season; fit pool = 1995+ debuts, anchors ≤ as_of-1, targets censored at as_of. Pooled across as-of years unless noted.

Career-length checks come two ways. (1) **Long-horizon window** — for the earliest as-of years, every eval player's total fWAR over all seasons through the last complete one (14 / 10 seasons). Nothing is censored and nobody is dropped, so this is the honest level + ranking check for rest-of-career. (2) **Retired-only RoC** — players whose whole career is known (retired ≥3 seasons or 20 seasons elapsed). Conditioning on retirement drops exactly the players who kept producing, so it penalizes any model that projects long careers and flatters Marcel-ext; kept for completeness only. Marcel-ext is our survival-weighted extension of Marcel (Marcel has no career mode).

Knobs (anchor strength 0.8, k=100) were tuned on as-of 2012 + 2016 only (`scripts/sweep_mlb_comp.py`, `mlb_comp_sweep.csv`); 2019 and 2022 are untouched holdout — see the per-year tables. 2022's next-3 window is 2023-2025; 2019's includes the 60-game 2020 season.

## Hitters

### Next 3 seasons fWAR (pooled)

| stratum | n (3y) | comp RMSE | Marcel RMSE | comp MAE | Marcel MAE | comp ρ | Marcel ρ | p10–p90 cov |
|---|---|---|---|---|---|---|---|---|
| ALL | 2098 | 3.01 | 3.17 | 2.10 | 2.32 | 0.593 | 0.578 | 0.84 |
| age ≤25 | 600 | 3.74 | 3.75 | 2.78 | 2.75 | 0.568 | 0.559 | 0.83 |
| age 26-29 | 822 | 2.88 | 2.96 | 2.01 | 2.14 | 0.637 | 0.622 | 0.85 |
| age 30-33 | 485 | 2.59 | 2.91 | 1.79 | 2.21 | 0.469 | 0.464 | 0.82 |
| age 34+ | 191 | 1.73 | 2.62 | 1.11 | 2.05 | 0.289 | 0.317 | 0.84 |
| pos C | 329 | 2.51 | 2.82 | 1.76 | 2.12 | 0.576 | 0.586 | 0.84 |
| pos CI | 498 | 3.25 | 3.43 | 2.24 | 2.46 | 0.552 | 0.526 | 0.82 |
| pos DH | 59 | 3.65 | 3.75 | 2.49 | 2.73 | 0.690 | 0.700 | 0.85 |
| pos MI | 549 | 2.96 | 3.05 | 2.11 | 2.27 | 0.630 | 0.606 | 0.85 |
| pos OF | 663 | 3.02 | 3.18 | 2.11 | 2.34 | 0.583 | 0.568 | 0.85 |

### Long-horizon fWAR, as-of 2012: every player, all 14 seasons through 2026 (uncensored — primary career-level check)

| stratum | n | comp ρ | Marcel-ext ρ | comp RMSE | Marcel-ext RMSE | comp bias | Marcel-ext bias | p10–p90 cov |
|---|---|---|---|---|---|---|---|---|
| ALL | 524 | 0.608 | 0.571 | 7.65 | 7.80 | +1.54 | -1.05 | 0.85 |
| age ≤25 | 139 | 0.500 | 0.473 | 11.57 | 12.19 | +1.51 | -3.04 | 0.81 |
| age 26-29 | 203 | 0.642 | 0.600 | 6.82 | 6.49 | +1.82 | -0.54 | 0.88 |
| age 30-33 | 115 | 0.535 | 0.542 | 4.45 | 4.17 | +1.61 | +0.66 | 0.87 |
| age 34+ | 67 | 0.353 | 0.326 | 2.27 | 3.14 | +0.66 | -1.38 | 0.82 |
| pos C | 78 | 0.646 | 0.624 | 6.07 | 5.09 | +2.89 | +0.34 | 0.87 |
| pos CI | 127 | 0.538 | 0.460 | 9.71 | 10.85 | +0.07 | -2.72 | 0.83 |
| pos DH | 10 | 0.818 | 0.830 | 10.40 | 12.46 | -4.83 | -6.57 | 0.70 |
| pos MI | 139 | 0.607 | 0.574 | 7.12 | 6.99 | +2.09 | -0.93 | 0.83 |
| pos OF | 170 | 0.636 | 0.613 | 6.73 | 6.22 | +1.95 | -0.20 | 0.88 |

### Long-horizon fWAR, as-of 2016: every player, all 10 seasons through 2026 (uncensored — primary career-level check)

| stratum | n | comp ρ | Marcel-ext ρ | comp RMSE | Marcel-ext RMSE | comp bias | Marcel-ext bias | p10–p90 cov |
|---|---|---|---|---|---|---|---|---|
| ALL | 502 | 0.609 | 0.587 | 7.00 | 7.03 | +1.20 | -0.82 | 0.86 |
| age ≤25 | 143 | 0.570 | 0.581 | 10.99 | 11.15 | +0.77 | -2.57 | 0.82 |
| age 26-29 | 186 | 0.623 | 0.605 | 5.01 | 5.12 | +1.28 | -0.82 | 0.90 |
| age 30-33 | 130 | 0.364 | 0.375 | 4.31 | 3.76 | +1.62 | +0.90 | 0.83 |
| age 34+ | 43 | 0.241 | 0.297 | 2.38 | 2.68 | +0.99 | -0.15 | 0.91 |
| pos C | 84 | 0.542 | 0.540 | 4.86 | 5.02 | +1.46 | -0.14 | 0.85 |
| pos CI | 113 | 0.458 | 0.448 | 7.95 | 8.17 | +0.91 | -1.21 | 0.84 |
| pos DH | 8 | — | — | — | — | — | — | — |
| pos MI | 133 | 0.667 | 0.655 | 6.95 | 7.06 | +1.40 | -1.15 | 0.83 |
| pos OF | 164 | 0.664 | 0.603 | 7.38 | 7.09 | +1.19 | -0.48 | 0.90 |

### Rest of career fWAR (pooled, retired-only cohort — selection-biased, secondary)

| stratum | n (RoC) | comp ρ (mean) | comp ρ (p50) | Marcel-ext ρ | comp RMSE | Marcel-ext RMSE | p10–p90 cov |
|---|---|---|---|---|---|---|---|
| ALL | 1323 | 0.432 | 0.441 | 0.426 | 5.25 | 4.16 | 0.89 |
| age ≤25 | 265 | 0.397 | 0.394 | 0.392 | 8.41 | 5.88 | 0.88 |
| age 26-29 | 510 | 0.491 | 0.516 | 0.476 | 4.84 | 4.03 | 0.91 |
| age 30-33 | 374 | 0.339 | 0.364 | 0.351 | 3.69 | 3.38 | 0.87 |
| age 34+ | 174 | 0.256 | 0.276 | 0.294 | 1.97 | 2.64 | 0.88 |
| pos C | 208 | 0.428 | 0.445 | 0.458 | 4.48 | 3.47 | 0.89 |
| pos CI | 312 | 0.317 | 0.315 | 0.266 | 5.30 | 4.72 | 0.89 |
| pos DH | 22 | 0.591 | 0.634 | 0.589 | 7.78 | 7.12 | 0.86 |
| pos MI | 357 | 0.468 | 0.477 | 0.472 | 5.68 | 4.21 | 0.87 |
| pos OF | 424 | 0.481 | 0.495 | 0.471 | 5.02 | 3.78 | 0.91 |

### By as-of year

| stratum | n (3y) | comp RMSE | Marcel RMSE | comp MAE | Marcel MAE | comp ρ | Marcel ρ | p10–p90 cov |
|---|---|---|---|---|---|---|---|---|
| as_of 2012 | 524 | 3.16 | 3.40 | 2.20 | 2.50 | 0.617 | 0.585 | 0.82 |
| as_of 2016 | 502 | 3.09 | 3.25 | 2.17 | 2.40 | 0.599 | 0.588 | 0.84 |
| as_of 2019 | 525 | 2.77 | 2.87 | 1.99 | 2.13 | 0.599 | 0.603 | 0.85 |
| as_of 2022 | 547 | 3.01 | 3.14 | 2.03 | 2.28 | 0.550 | 0.529 | 0.85 |

## Pitchers

### Next 3 seasons fWAR (pooled)

| stratum | n (3y) | comp RMSE | Marcel RMSE | comp MAE | Marcel MAE | comp ρ | Marcel ρ | p10–p90 cov |
|---|---|---|---|---|---|---|---|---|
| ALL | 2082 | 2.31 | 2.49 | 1.53 | 1.71 | 0.537 | 0.521 | 0.82 |
| age ≤25 | 508 | 2.89 | 2.99 | 1.99 | 2.05 | 0.538 | 0.527 | 0.81 |
| age 26-29 | 928 | 2.17 | 2.31 | 1.46 | 1.59 | 0.542 | 0.522 | 0.84 |
| age 30-33 | 442 | 2.09 | 2.29 | 1.34 | 1.57 | 0.488 | 0.486 | 0.80 |
| age 34+ | 204 | 1.66 | 2.36 | 1.09 | 1.68 | 0.423 | 0.429 | 0.83 |
| pos RP | 1224 | 1.50 | 1.63 | 0.98 | 1.13 | 0.360 | 0.336 | 0.81 |
| pos SP | 858 | 3.12 | 3.36 | 2.31 | 2.53 | 0.600 | 0.580 | 0.83 |

### Long-horizon fWAR, as-of 2012: every player, all 14 seasons through 2026 (uncensored — primary career-level check)

| stratum | n | comp ρ | Marcel-ext ρ | comp RMSE | Marcel-ext RMSE | comp bias | Marcel-ext bias | p10–p90 cov |
|---|---|---|---|---|---|---|---|---|
| ALL | 481 | 0.582 | 0.519 | 6.04 | 6.19 | +0.67 | -0.67 | 0.83 |
| age ≤25 | 140 | 0.583 | 0.558 | 7.41 | 7.78 | +0.39 | -2.05 | 0.83 |
| age 26-29 | 209 | 0.509 | 0.443 | 6.22 | 6.43 | +0.56 | -0.80 | 0.80 |
| age 30-33 | 72 | 0.593 | 0.579 | 3.97 | 3.29 | +1.44 | +0.72 | 0.86 |
| age 34+ | 60 | 0.427 | 0.426 | 3.19 | 2.99 | +0.75 | +1.34 | 0.87 |
| pos RP | 265 | 0.386 | 0.301 | 3.53 | 3.87 | +0.16 | -0.28 | 0.84 |
| pos SP | 216 | 0.592 | 0.541 | 8.12 | 8.18 | +1.29 | -1.14 | 0.81 |

### Long-horizon fWAR, as-of 2016: every player, all 10 seasons through 2026 (uncensored — primary career-level check)

| stratum | n | comp ρ | Marcel-ext ρ | comp RMSE | Marcel-ext RMSE | comp bias | Marcel-ext bias | p10–p90 cov |
|---|---|---|---|---|---|---|---|---|
| ALL | 512 | 0.590 | 0.596 | 5.02 | 4.97 | +0.68 | -0.28 | 0.83 |
| age ≤25 | 136 | 0.611 | 0.571 | 7.04 | 6.96 | +1.30 | -0.64 | 0.83 |
| age 26-29 | 215 | 0.604 | 0.613 | 4.52 | 4.57 | +0.36 | -0.53 | 0.85 |
| age 30-33 | 124 | 0.486 | 0.531 | 3.63 | 3.40 | +0.59 | +0.36 | 0.82 |
| age 34+ | 37 | 0.297 | 0.322 | 1.99 | 1.92 | +0.61 | +0.40 | 0.81 |
| pos RP | 288 | 0.407 | 0.427 | 2.50 | 2.47 | +0.43 | +0.13 | 0.84 |
| pos SP | 224 | 0.630 | 0.638 | 7.05 | 6.97 | +1.01 | -0.80 | 0.83 |

### Rest of career fWAR (pooled, retired-only cohort — selection-biased, secondary)

| stratum | n (RoC) | comp ρ (mean) | comp ρ (p50) | Marcel-ext ρ | comp RMSE | Marcel-ext RMSE | p10–p90 cov |
|---|---|---|---|---|---|---|---|
| ALL | 1248 | 0.418 | 0.446 | 0.419 | 4.18 | 3.50 | 0.86 |
| age ≤25 | 239 | 0.496 | 0.521 | 0.495 | 5.96 | 4.69 | 0.87 |
| age 26-29 | 543 | 0.420 | 0.438 | 0.393 | 4.14 | 3.55 | 0.86 |
| age 30-33 | 299 | 0.393 | 0.418 | 0.426 | 3.20 | 2.67 | 0.86 |
| age 34+ | 167 | 0.318 | 0.342 | 0.296 | 2.40 | 2.47 | 0.86 |
| pos RP | 791 | 0.272 | 0.299 | 0.269 | 2.06 | 1.98 | 0.88 |
| pos SP | 457 | 0.533 | 0.559 | 0.536 | 6.35 | 5.16 | 0.82 |

### By as-of year

| stratum | n (3y) | comp RMSE | Marcel RMSE | comp MAE | Marcel MAE | comp ρ | Marcel ρ | p10–p90 cov |
|---|---|---|---|---|---|---|---|---|
| as_of 2012 | 481 | 2.46 | 2.61 | 1.64 | 1.77 | 0.578 | 0.538 | 0.83 |
| as_of 2016 | 512 | 2.35 | 2.45 | 1.55 | 1.68 | 0.580 | 0.582 | 0.83 |
| as_of 2019 | 545 | 2.20 | 2.45 | 1.46 | 1.69 | 0.475 | 0.457 | 0.83 |
| as_of 2022 | 544 | 2.23 | 2.47 | 1.48 | 1.68 | 0.512 | 0.503 | 0.80 |

