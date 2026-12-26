# Phase 4 | ODI ranking review

> Historical research record. Release status refers to this phase. See the [current local workflow and results](README.md).

Historical Phase 4 results. See [Phase 5C](PHASE5C.md) for the corrected innings denominators and final-over diagnostic.

**Candidate only.** The historical dashboard, agent and ICC regressor still read the prior release. The revised table has 474 players and retains 35% PPI, 35% CFS and 30% ENS. All player statistics refer to the available June 2002–June 2026 records. The ICC model and its validation metrics have not been updated for these features.

## What changed

| Batter | Previous rank | Candidate rank | Previous score | Candidate score |
|---|---:|---:|---:|---:|
| V Kohli | 1 | 1 | 80.28 | 80.53 |
| KC Sangakkara | 4 | 2 | 65.59 | 69.98 |
| RG Sharma | 2 | 3 | 70.93 | 69.32 |
| AB de Villiers | 3 | 4 | 68.82 | 69.07 |
| SR Tendulkar | 10 | 5 | 58.61 | 60.59 |
| LRPL Taylor | 12 | 6 | 58.24 | 60.18 |
| TM Dilshan | 8 | 7 | 58.95 | 59.82 |
| JE Root | 11 | 8 | 58.24 | 59.09 |
| Shakib Al Hasan | 14 | 9 | 57.82 | 58.18 |
| DJ Mitchell | 39 | 10 | 51.73 | 58.17 |
| Babar Azam | 6 | 11 | 59.67 | 58.16 |
| MS Dhoni | 5 | 14 | 61.17 | 57.35 |

The two rankings agree at Spearman 0.9013 across 474 matching labels. Six of the old top ten and 41 of the top 50 remain. Median absolute movement is 33.5 places. Cohort and scaling changes make score differences descriptive. Old labels can represent multiple people or fragments of a career. In particular, Mohammad Yousuf and Yousuf Youhana now share one registry ID. The comparison uses the old Mohammad Yousuf row and omits the duplicate historical label. New calculations use registry IDs throughout.

Dhoni's PPI moves from 61.62 to 49.09, CFS from 52.99 to 52.43 and ENS from 70.19 to 72.74. The weighted PPI decline accounts for about 4.39 points, partly offset by a 0.77-point ENS increase. The overall ranking changes cannot be assigned to the WPA fix alone.

## Probability model and individual WPA

The Phase 3 comparison included a training prevalence benchmark, logistic regression, Random Forest and isotonic versions of both classifiers. The earlier notebook also explored individual trees, XGBoost and gradient boosting using overlapping matches. The two re-evaluated model families suffice for a focused linear versus nonlinear comparison. No claim of global optimality is justified.

A probability model can score well overall yet produce implausible local changes. On 113 first-innings opening fours without extras the Phase 3 logistic model averaged 74.5% while the observed win rate was 50.4%. Current run rate on one ball was unstable. The Phase 4 candidate fits separate standardized logistic regressions per innings. Setting a total uses runs, legal balls used and wickets. Chasing uses runs needed, wickets and log((runs needed + 5)/(balls left + 6)). The added five runs and six balls represent one approximate neutral over and are a modeling choice. The candidate averaged 51.1% for the same 113 fours. All 554,665 credited wicket-free dot balls reduced batting-team probability. Some late chase boundaries still reduce it when they consume a ball without sufficiently closing the gap.

| Validation | Model | AUC | Brier | Log loss |
|---|---|---:|---:|---:|
| Grouped | Phase 3 logistic | 0.8284 | 0.1686 | 0.4979 |
| Grouped | Innings logistic | 0.8278 | 0.1688 | 0.4989 |
| 2022–2025 | Phase 3 logistic | 0.8087 | 0.1788 | 0.5246 |
| 2022–2025 | Innings logistic | 0.8073 | 0.1795 | 0.5274 |

The candidate gives up a small amount of aggregate predictive accuracy for more plausible event changes. Last-over grouped Brier loss also increased from 0.0596 to 0.0728, although log loss decreased from 0.3156 to 0.2314. This is exploratory. Feature design was informed by diagnostics on this snapshot, so later-period results are reused comparisons. The candidate warrants further calibration checks before any release.

The five match folds are inherited from Phase 3. For each test fold, three other folds fit the models and the reserved calibration fold stays unused. A separate 2002–2018 fit evaluates 2022–2025. The ranking uses only retrospective held-out probabilities. These can use later years. Each fit excludes all deliveries from its own test matches. Final chase outcomes enter only as the observed terminal probability after the final event. They are excluded from fitting and performance metrics.

The opening probability is calculated from the state before the first event. Subsequent changes use consecutive probabilities in the same innings. Attribute legal, no-extra ordinary balls and clear single bowler dismissals of the striker to that striker. Extras, run-outs, multiple dismissals, retirements and ambiguous events remain team contributions. These conventions avoid assigning blame when individual responsibility cannot be identified. A partner's delivery never enters another batter's individual sum.

- 1,077,679 of 1,122,569 eligible events received striker attribution. The other 44,890 account for 6.41% of absolute probability movement. All 72 clean opening-ball dismissals received negative credit.
- Each of 4,064 innings reconciles player sums plus team residual to closing minus opening probability within 1e−10. Across the innings break, the two estimates differ by 9.47 percentage points on average in absolute terms, with a maximum of 48.84. This transition is stored separately as reset_to_chase and never assigned to a player. The models are not continuous across innings.
- WPA is signed, descriptive and dependent on match opportunities. One unit is 100 probability points accumulated over events. It is neither a literal win count nor a causal effect. A raw total and its normalized C1 score are different quantities.

## Scoring specification

Qualification retains the historical integer-truncated 75th percentile of non-wide balls faced by players with at least one ball, now 582. Aggregation excludes super overs. Min–max subscore scaling uses qualified players to prevent extremely short careers setting endpoints. Scaling all players is tested separately. Shrinkage uses (observed total + k × pooled rate)/(opportunities + k). Pool rates across all observed players in that context. Missing opportunities receive the rate prior and no experience credit. Exposure is shown separately. This is empirical smoothing with fixed strengths. Scores and pillar totals are rounded to two decimals. Tied final scores share the minimum rank and subsequent ranks skip tied positions.

**PPI** retains 25/30/25/20. Pre-delivery wickets and legal balls determine entry. Only non-wide deliveries inside the situation count for S1, S2 and S4. No median-length or World Cup minimum applies.

- S1 uses three or more wickets already lost in the first 120 legal balls of innings one. Weight runs per qualifying innings, strike rate and experience 45/35/20. Prior strengths are 30 innings and 200 balls.
- S2 uses eligible chases of at least 250 from legal ball 181 onward. Weight strike rate, chase success, runs per qualifying innings and experience 35/25/30/10. Use 200 balls and 20 innings.
- S3 uses all recorded World Cup batting innings with actual named dismissals. Weight average, frequency of 30-plus and experience 45/35/20. Use 10 dismissals and 10 innings. Of 474 players, 153 had no recorded World Cup opportunity.
- S4 uses three or more wickets already lost within the first 150 legal balls of won chases. Weight strike rate, runs per qualifying innings and experience 50/35/15. Use 200 balls and 20 innings. This measures recovery conditional on victory. The all-chases alternative tests selection sensitivity.

**CFS** retains 40/35/25. C1 uses 60% normalized total WPA and 40% normalized mean WPA shrunk by 30 innings. Count innings with any credited event. C2 divides top-score credit among tied leaders with positive scores. Use only decisive results, subtract each actual team's win rate excluding that match (fallback 0.5), shrink the weighted excess toward zero with 15 credits, and combine normalized excess and experience 60/40. C3 uses off-bat team totals above zero. Dominance thresholds remain 25%, 30%, 35% and 40% for totals below 100, 200, 300 and otherwise. Combine the rate shrunk by 30 innings with experience 80/20.

**ENS** retains 35/30/35. Weight each year's inverse relative scoring rate by player balls, then multiply by the corrected average. Volume uses log(1 + runs). Team-year opposition quality uses 40% inverted era-relative economy and 60% inverted bowling strike rate, using legal deliveries, bat runs plus wides and no-balls, and bowler dismissals. Keep the historical 12-team list, the lower-quartile team-year exposure filter and require a wicket. Average quality by runs scored. A missing team-year uses mean observed quality across batter innings. For 24 players every run has imputed opposition quality. Median imputed share across players is 6.2%. Team-year aggregates include the focal player’s results and describe the observed period only.

## Stability

The 59 comparisons include the historical release, 19 weight combinations within ±10 percentage points in five-point increments, eight design changes, 25 single-year omissions and six World Cup omissions. All retain V Kohli at number one. No settings were selected to preserve a named player's position.

| Change | Spearman agreement | Top ten retained | Maximum absolute movement |
|---|---:|---:|---:|
| Nearby weight grid | 0.9950–1.0000 | 8–10 | 59 |
| Half / double prior strength | 0.9992–0.9994 | 9 | 23 |
| All qualifying chases for S4 | 0.9973 | 9 | 41 |
| Partner-inclusive span with same probabilities | 0.9936 | 9 | 61 |
| Zero scores for missing opportunities | 0.9571 | 10 | 188 |
| Scale all players | 0.9897 | 9 | 81 |
| All opponent teams subject to exposure filter | 0.9790 | 9 | 133 |
| Five credited events per WPA innings | 0.9991 | 9 | 33 |

Omitting one year retained at least seven top-ten players. Omitting one World Cup retained at least eight. These checks recompute qualification, priors, opposition, normalization and ranks with the existing held-out event probabilities fixed. They do not retrain the probability models. The comparisons report common-player correlation, with raw movements affected by changes in eligibility. Career runs correlate 0.785 with final score. The 35/35/30 weights remain a design choice. Sparse participation, imputation and repeated volume rewards remain limitations.

## Reproduce

Use the Phase 3 environment specified in requirements-wp.txt and the local ODI and World Cup snapshot. From the repository root run the commands in order. If the corrected state and matching Phase 3 outputs already exist, start at ranking.py.

```sh
python scripts/build_state.py
python scripts/evaluate_wp.py
python scripts/report_wp.py
python scripts/ranking.py
python -m unittest discover -s tests -v
```

Notebook order is 01 → 03 → 02. The historical feature notebook is preserved at Git commit f07b558 and in the local baseline. Notebook 02 now reads the review outputs or rebuilds them when requested. Keep notebook 04 separate until the ICC mapping review. The Phase 4 builder writes under data/processed/ranking_review only, including the event ledger, per-innings WPA, reconciliation, model checks, pillar files, master, similarity, historical comparison and stability tables.
