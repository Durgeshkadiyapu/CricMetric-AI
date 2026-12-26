# ODI win probability | Phase 3 validation

> Historical research record. Release status refers to this phase. See the [current local workflow and results](README.md).

**Primary result.** Plain logistic regression scored **0.8087 AUC**, **0.1788 Brier loss** and **0.5246 log loss** across 447 later matches (240,626 post-delivery states). It is the preferred starting point for the next attribution review. The original application and rankings still use the historical release. No player contributions have been recomputed.

## Main chronological comparison

| Model | ROC AUC ↑ | Brier ↓ | Log loss ↓ | 10-bin calibration error ↓ | Equal-match Brier ↓ | Wrong exact 0 or 1 |
|---|---:|---:|---:|---:|---:|---:|
| Training win fraction | 0.5000 | 0.2500 | 0.6932 | 0.0059 | 0.2500 | 0 |
| Logistic regression | 0.8087 | 0.1788 | 0.5246 | 0.0339 | 0.1713 | 0 |
| Logistic + isotonic | 0.8080 | 0.1783 | 0.5567 | 0.0255 | 0.1710 | 275 |
| Random forest | 0.7910 | 0.1911 | 0.5945 | 0.0656 | 0.1829 | 91 |
| Forest + isotonic | 0.7907 | 0.1865 | 0.5994 | 0.0323 | 0.1793 | 436 |

- The forest's raw training AUC was 0.9112 and its test AUC was 0.7910. Logistic regression moved from 0.8386 to 0.8087. The larger forest gap is consistent with overfitting. Changes across eras could also contribute.
- Isotonic regression reduces average squared error for the forest, yet increases log loss. It assigned zero probability to 292 winning states and certainty to 144 losing states. For logistic regression, the small Brier improvement comes with 275 wrong extremes and worse log loss. Raw logistic is the simpler candidate for further assessment. No model has been promoted automatically.
- Across whole matches, calibrated forest minus plain logistic Brier loss was +0.00803 (approximate 95% interval +0.00453 to +0.01152). Isotonic logistic minus raw logistic was −0.00023 (−0.00129 to +0.00082). These paired t intervals use one difference per match and condition on the fitted models. They omit training uncertainty and possible series or team dependence. Treat exploratory comparisons with caution.
- AUC measures ordering. Brier and log loss measure probability quality. The small calibration error of the constant predictor illustrates why calibration alone cannot measure usefulness.

## Validation design

The state snapshot contains 2,544 matches. We retain the 2,032 with unambiguous standard states under [the coverage rule](STATE.md). This excludes 512 matches, including interrupted or uncertain targets, clock anomalies, outside-delivery penalties, ties and no-results. The estimates apply to the retained population. Of 1,122,569 eligible rows, 2,032 final chase events were removed because the result was known. The first-innings endpoint remains a live match state. Every prediction describes the current batting team's eventual win probability **after** the recorded event.

1. Primary split by match date used 2002–2018 to fit (1,367 matches, 758,448 states), 2019–2021 to calibrate (191 matches, 106,429 states), and 2022–2025 for evaluation (447 matches). The same models separately scored the incomplete 2026 period through June 10 (27 matches, 15,034 states).
2. Earlier chronological check used 2002–2015 to fit, 2016–2018 to calibrate and 2019–2021 to test. The two windows are separate experiments with shared historical data.
3. Five retrospective folds use shuffled, sorted unique match IDs with seed 42. Each round uses three folds to fit, the next fold after the test fold for calibration, and one fold to test. Each match is scored once. Pooled cross-fitted scores allow future years in development and answer a different question from chronological testing.
4. A diagnostic random split uses roughly 60% of deliveries for fitting, 20% for calibration and 20% for testing. It deliberately violates match separation. Its purpose is to measure the sensitivity of results to splitting with the corrected data and similar training fractions. Never use it for attribution.

No match crosses fit, calibration and evaluation roles in a valid split. The scaler fits only on training rows. All models see the same nine inputs from the historical specification using corrected counts. The chase target never enters first-innings features. IDs, outcomes, dates and innings-end flags stay outside model inputs. The forest retains 200 trees, depth 16, minimum split 10, minimum leaf 1 and log2 feature sampling. Parallelism is limited to four workers. Historical settings came from earlier work on overlapping data, so these are retrospective re-evaluations. No additional search was conducted on the evaluation sets.

## Comparison across protocols

| Evaluation | Matches | Plain logistic AUC | Calibrated forest AUC |
|---|---:|---:|---:|
| Random deliveries, contaminated control | 2,032 | 0.8305 | 0.8699 |
| Five grouped folds, pooled | 2,032 | 0.8284 | 0.8076 |
| Earlier chronological test, 2019–2021 | 191 | 0.8285 | 0.8095 |
| Main chronological test, 2022–2025 | 447 | 0.8087 | 0.7907 |
| Partial 2026 | 27 | 0.7822 | 0.7763 |

All 2,032 control matches occurred in all three partitions. Whole-match separation reversed the apparent advantage of the forest. For the main test, logistic AUC was 0.7145 in the first innings and 0.8919 in the chase. Known targets and late-match states make the latter easier. Report both when discussing the pooled result.

The old notebook recorded 0.8465 for its calibrated forest, with all 2,544 matches shared between training and test. Its split, state definitions, population and calibration procedure differ. The gap to the new chronological score cannot be attributed entirely to leakage. The old README's 0.8488 and example probability were retired.

## Reproduce locally

For the evaluation only, use a separate Python 3.14.5 environment with the versions in requirements-wp.txt. The application has its own requirements. Run from the project root on the same corrected state snapshot.

```sh
python -m pip install -r requirements-wp.txt
python scripts/build_state.py
python scripts/evaluate_wp.py
python scripts/report_wp.py
python -m unittest discover -s tests -v
```

The model evaluation uses no external services. Notebook 03 reads completed outputs or runs the evaluation on first use. A full run writes only to data/processed/wp_evaluation. The folder contains split assignments, input hash, configuration, fitted primary models, prediction tables and summaries. Only load trusted locally generated joblib files with a matching environment. Numeric results can vary slightly by platform.

Metrics weight deliveries unless labeled match-weighted. For log loss alone, probabilities are clipped to [1e−15, 1−1e−15] in double precision. Calibration error uses ten equal-width probability bins weighted by observation count. Phase tables use legal balls 0–60, 61–240 and 241–300. The checks table records overlap across any two partitions. The paired differences use A minus B, where positive favors B. Confidence intervals for pooled folds and the random control are descriptive because of dependence across fits or leakage.

Method references include [scikit-learn grouped and time-aware validation](https://scikit-learn.org/stable/modules/cross_validation.html) and [probability calibration](https://scikit-learn.org/stable/modules/calibration.html).
