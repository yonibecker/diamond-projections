# Walk-forward validation

Generated: 2026-05-03

| metric | hitter | pitcher |
|---|---|---|
| Holdout drafts | 2016-2019 | 2016-2019 |
| Pool size | 7785 | 8857 |
| Holdout size | 458 | 570 |
| MLBer base rate | 0.323 | 0.161 |
| Star base rate | 0.039 | 0.039 |
| P(MLBer) AUC | 0.883 | 0.887 |
| P(MLBer) Brier | 0.175 | 0.256 |
| P(Star) AUC | 0.934 | 0.903 |
| P(Star) Brier | 0.068 | 0.049 |
| Career WAR RMSE | 5.628 | 3.042 |
| Career WAR MAE | 3.387 | 1.805 |

### Interpretation

- **AUC** 0.5 = random; 0.7 = decent for prospect projection; 0.8+ = strong.
- **Brier** is MSE of probabilities. Lower is better.
  Base-rate-predictor Brier ≈ p(1-p). Anything lower than that is model value.
- **Career WAR RMSE** should improve as comp pool and features improve.