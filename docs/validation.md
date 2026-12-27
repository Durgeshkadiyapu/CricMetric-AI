# Validation

## Can the model score unseen matches?

A random split by delivery put all 2,032 eligible matches on both sides of the split. Adjacent states share a result, so this comparison is only a leakage check. The chronological comparison uses 2002-2018 for fitting, reserves 2019-2021 for calibration and evaluates 240,626 states from 447 matches in 2022-2025. The partial 2026 sample is separate.

A probability model can score well overall yet produce implausible local changes. On 113 first-innings opening fours without extras the pooled logistic model averaged 74.5% while the observed win rate was 50.4%. Current run rate on one ball was unstable. The innings model fits separate standardized logistic regressions per innings. Setting a total uses runs, legal balls used and wickets. Chasing uses runs needed, wickets and log((runs needed + 5)/(balls left + 6)). The added five runs and six balls represent one approximate neutral over and are a modeling choice. The innings model averaged 51.1% for the same 113 fours. All 554,665 credited wicket-free dot balls reduced batting-team probability. Some late chase boundaries still reduce it when they consume a ball without sufficiently closing the gap.

| Validation | Model | AUC | Brier | Log loss |
|---|---|---:|---:|---:|
| Grouped | pooled logistic | 0.8284 | 0.1686 | 0.4979 |
| Grouped | Innings logistic | 0.8278 | 0.1688 | 0.4989 |
| 2022–2025 | pooled logistic | 0.8087 | 0.1788 | 0.5246 |
| 2022–2025 | Innings logistic | 0.8073 | 0.1795 | 0.5274 |

The innings model gives up a small amount of aggregate predictive accuracy for more plausible event changes. Last-over grouped Brier loss also increased from 0.0596 to 0.0728, although log loss decreased from 0.3156 to 0.2314. This is exploratory. Feature design was informed by diagnostics on this snapshot, so later-period results are reused comparisons. Late-innings calibration remains a limitation.

## How stable are the rankings?

All 19 weight settings retained at least nine of the original top ten. Across 31 tests omitting a year or tournament, at least eight remained. Removing matches also changes eligibility. Across those tests, 132 batters fell below the qualifying threshold at least once. The top group is more stable than the exact order.

## How closely do the scores track ICC ratings?

The fixed score has Pearson correlation **0.741** with the highest usable January ICC rating for 233 matched players. The table below tests a separate regression task on the same players. Each row pools held-out predictions from the same five player folds with seed 42.

| Rating estimator | MAE in rating points | R² |
|---|---:|---:|
| Training mean | 86.05 | -0.016 |
| Runs and average | 48.34 | 0.626 |
| Linear regression | 40.48 | 0.724 |
| Standardised Ridge (alpha 1) | 40.39 | 0.724 |
| Random forest | 41.18 | 0.699 |
| XGBoost | 42.51 | 0.691 |

Across ten partitions (seeds 42-51), mean MAE was 40.45 for Ridge and 40.53 for ordinary linear regression. That small difference gives little reason to claim one generalises better. The same benchmark informed selection. Players share matches, the rating sample covers only part of the population, and some features include performances after a player's peak rating. These estimates measure retrospective agreement.

The dashboard explains rank through the three weighted terms. Ridge estimates an ICC rating from ten features. Tree SHAP explains the separate XGBoost rating estimate. Neither regression sets the ranking.
