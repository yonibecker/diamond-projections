# Walk-forward validation

Generated: 2026-04-30

| metric | hitter | pitcher |
|---|---|---|
| Holdout drafts | 2016-2019 | 2016-2019 |
| Pool size | 7657 | 8666 |
| Holdout size | 460 | 573 |
| MLBer base rate | 0.322 | 0.164 |
| Star base rate | 0.041 | 0.040 |
| P(MLBer) AUC | 0.871 | 0.887 |
| P(MLBer) Brier | 0.187 | 0.257 |
| P(Star) AUC | 0.938 | 0.919 |
| P(Star) Brier | 0.068 | 0.049 |
| Career WAR RMSE | 5.989 | 3.472 |
| Career WAR MAE | 3.727 | 1.951 |

### Interpretation

- **AUC** 0.5 = random; 0.7 = decent for prospect projection; 0.8+ = strong.
- **Brier** is MSE of probabilities. Lower is better.
  Base-rate-predictor Brier ≈ p(1-p). Anything lower than that is model value.
- **Career WAR RMSE** should improve as comp pool and features improve.