# Tier 8 — n0 grid search

Generated: 2026-05-05
train_until=2015, holdout_drafts=2016-2019, likelihood maturity buffer=5y

AUC includes hard-floor cases (P(MLBer)=1 when ≥500 PA / 200 IP AND ≥2 WAR). The `bayes` columns exclude floor cases — those are fixed at 1.0 regardless of `n0`, so optimizing on them isolates the soft Bayesian update.

## hitter

| n0 | tier8 P(MLBer) AUC | (bayes-only) | tier8 Brier | raw AUC | raw (bayes-only) |
|---|---|---|---|---|---|
|    50 | 0.9644 | 0.6429 | 0.1904 | 0.9151 | 0.7028 |
|   100 | 0.9638 | 0.6432 | 0.1881 | 0.9151 | 0.7028 |
|   200 | 0.9644 | 0.6452 | 0.1836 | 0.9151 | 0.7028 |
|   300 | 0.9641 | 0.6475 | 0.1795 | 0.9151 | 0.7028 |
|   500 | 0.9655 | 0.6517 | 0.1722 | 0.9151 | 0.7028 |
|   750 | 0.9650 | 0.6577 | 0.1647 | 0.9151 | 0.7028 |
|  1000 | 0.9652 | 0.6590 | 0.1587 | 0.9151 | 0.7028 |

**Best n0 for hitter (by `tier8_mlber_auc_bayes`):** 1000 → AUC 0.6590 (Brier 0.1587, floor cases n=138 of 458)

## pitcher

| n0 | tier8 P(MLBer) AUC | (bayes-only) | tier8 Brier | raw AUC | raw (bayes-only) |
|---|---|---|---|---|---|
|    50 | 0.9922 | nan | 0.3569 | 0.8526 | nan |
|   100 | 0.9916 | nan | 0.3499 | 0.8526 | nan |
|   200 | 0.9942 | nan | 0.3405 | 0.8526 | nan |
|   300 | 0.9915 | nan | 0.3347 | 0.8526 | nan |
|   500 | 0.9942 | nan | 0.3284 | 0.8526 | nan |
|   750 | 0.9917 | nan | 0.3245 | 0.8526 | nan |
|  1000 | 0.9919 | nan | 0.3224 | 0.8526 | nan |

**Best n0 for pitcher (by `tier8_mlber_auc`):** 200 → AUC 0.9942 (Brier 0.3405, floor cases n=97 of 570)
