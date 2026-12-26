# Phase 5 | ODI batter rankings and external evaluation

> Historical research record. Release status refers to this phase. See the [current local workflow and results](README.md).

Original Phase 5 results. [Phase 5C](PHASE5C.md) supersedes the snapshot metrics and documents missing opportunities.

**Research candidate for the available 27 June 2002 to 10 June 2026 records.** The historical dashboard, chatbot, models and Phase 4 outputs remain separate. The [Phase 4 methodology](RANKING.md) still defines event attribution, state eligibility, scoring and normalization except for the changes below. [Evaluation choices](PHASE5_PLAN.md) were recorded after Phase 4B and before combined scoring. This is an exploratory reanalysis of previously inspected data.

## Results

The same 474 registry IDs qualified at 582 balls. Rank agreement with Phase 4 was Spearman 0.9632. Eight of the top ten and 44 of the top 50 remained. Median movement was 20 places, maximum 156. Scores are cohort-relative. A higher rank can accompany a lower score.

| Batter | Rank before → after | Score before → after | PPI | CFS | ENS | Weight range | Year omission range |
|---|---:|---:|---:|---:|---:|---:|---:|
| Virat Kohli | 1 → 1 | 80.53 → 79.90 | 72.01 | 90.11 | 77.18 | 1 | 1 |
| AB de Villiers | 4 → 2 | 69.07 → 69.12 | 64.72 | 71.91 | 71.01 | 2 | 2–4 |
| Kumar Sangakkara | 2 → 3 | 69.98 → 68.60 | 66.14 | 69.19 | 70.79 | 3 | 2–4 |
| Rohit Sharma | 3 → 4 | 69.32 → 67.09 | 61.16 | 71.21 | 69.19 | 4 | 2–4 |
| Sachin Tendulkar | 5 → 5 | 60.59 → 60.90 | 51.58 | 63.56 | 68.67 | 5–7 | 5–14 |
| Ross Taylor | 6 → 6 | 60.18 → 60.73 | 59.81 | 58.45 | 64.47 | 6–7 | 5–16 |
| Shakib Al Hasan | 9 → 7 | 58.18 → 60.55 | 69.71 | 55.24 | 56.07 | 5–11 | 5–11 |
| Daryl Mitchell | 10 → 8 | 58.17 → 60.02 | 50.93 | 62.72 | 67.49 | 6–9 | 6–21 |
| Andrew Symonds | 17 → 9 | 56.61 → 59.33 | 58.10 | 60.32 | 59.62 | 8–10 | 7–17 |
| Babar Azam | 11 → 10 | 58.16 → 58.47 | 47.06 | 64.21 | 65.08 | 8–14 | 8–19 |
| MS Dhoni | 14 → 13 | 57.35 → 57.12 | 47.53 | 53.87 | 72.09 | 9–16 | 10–18 |

## What can I defend in an interview?

**What does this rank measure?** Each score combines 35% pressure performance, 35% contribution and 30% era and opponent context on recorded ODI performances. The weights express a research judgment. No player-specific parameter or ICC label enters the formula. Win probabilities are estimated out of match. The weighted index itself is deterministic. Performance, opportunity and longevity all contribute. The ranking cannot establish an all-time order of individual ability.

**Why are the top names so close?** De Villiers leads Sangakkara by 0.52 points. His CFS advantage is worth 0.95 points, which offsets 0.50 points less from PPI. The ENS difference adds 0.07. Both can place anywhere from second to fourth when a single year is omitted. There is no statistical basis here for declaring one intrinsically better.

**Why did Mitchell rise after smoothing?** His observed 2,689 runs in 53 innings and 45 dismissals yield 59.76. The average entering the era calculation fell to 54.95. His positive top-score and dominance rates relative to opportunity increased CFS from 53.39 to 62.72. The weighted changes were +3.27 from CFS, −0.56 from PPI and −0.85 from ENS before final rounding. Retaining the previous C2/C3 method alone would place him 12th. Removing 2023 places him 21st. His observed results are strong and unusually sensitive to that period.

**Why is Dhoni 13th?** He led cumulative final-ten-over chase WPA in Phase 4B, a narrow measure affected by volume. The WPA ledger is unchanged. His CFS rose 52.43 → 53.87, while PPI fell 49.09 → 47.53 and ENS fell 72.74 → 72.09. He had 50 contested S2 innings versus 59 high-target innings under the earlier rule. Those sets overlap only partly. Lower-order opportunities are addressed in two inputs. There is no guarantee of role neutrality across all ten inputs.

**Why can’t this settle Tendulkar’s standing?** His available 6,433 runs cover 34.9% of the [18,426 ODI runs recorded by ICC](https://www.icc-cricket.com/news/virat-kohli-scales-another-remarkable-odi-record). Only five observed innings enter revised S2. No statistical adjustment recovers the missing situations. First and last dates describe observed participation. There are also no Afghanistan matches in this snapshot. [Cricsheet documents the withholding of Afghanistan matches](https://cricsheet.org/downloads/). Opponents lose those observations too.

## Changes and checks

**S2.** Use eligible chase deliveries from over 31, excluding wides, with pre-delivery batting-team win probability from 20% to 80% inclusive. Keep the original scoring terms and priors. This captures competitive states, including low-target chases. It deliberately excludes many extreme situations and cannot measure psychological pressure. The original target of 250 selected 98,176 deliveries. The new rule selects 47,939, retaining 30,565 and including 17,374 previously missed. The reduction in sample size matters. Compared with the candidate, 10–90% and 30–70% windows each retain nine top-ten players, with median moves of four and five. The bounds are design choices. The retrospective probability model has calibration limitations and can use later matches for training. S4 still measures recovery conditional on winning.

**C2 and C3.** Infer entry from first appearance at either end. Use positions 1–2, 3–4, 5–7 and 8+, excluding ambiguous entries from relative rates. Three qualified batter innings lacked a usable entry. Fit separate additive linear adjustments for top-score share in decisive innings and dominance in positive off-bat team totals. Subtract each player's mean from the outcomes and position and innings indicators before fitting. This estimates effects using changes within a player, avoiding differences in average player ability across roles. Each scoring reference excludes the focal player. Center the fitted position and innings effects at the other players' observed mix and add their pooled outcome mean. Use this as a linear benchmark. It need not be bounded like a probability.

Sum actual minus benchmark and divide by eligible opportunities plus 15 for leadership or 30 for dominance. This shrinks small residual samples toward zero. C2 combines 60% existing team-adjusted win excess and 40% relative leadership, replacing the raw top-score count. C3 combines 80% relative dominance with 20% experience. The C2 change affects both position and volume. The raw top-score count and career average remain available. WPA, the S1/S3/S4 definitions, log run volume and all main weights remain unchanged.

| Within-player difference for positions 5+ minus 1–4 | Raw | First draft using group rates | Within-player adjustment | Mean absolute gap before → after |
|---|---:|---:|---:|---:|
| Top-score share, 148 batters | −4.11 pp | +3.52 pp | +0.54 pp | 8.77 → 7.96 pp |
| Dominance, 152 batters | −3.73 pp | +3.09 pp | +0.71 pp | 6.85 → 6.17 pp |

Reference effects for this diagnostic exclude each entire held-out player fold. Require at least ten innings per group per batter for the relevant outcome. The first draft reversed most of the gap, so the method was revised after inspecting this diagnostic. These checks test the underlying outcome adjustments before shrinkage. They are internal checks, with substantial individual variation. Role assignments remain observational.

**ENS.** Use (observed runs + 10 × pooled qualified average) / (dismissals + 10) before era adjustment. The strength mirrors S3. In three chronological thirds, estimate from the other two with the focal batter excluded from the prior. Require at least five dismissals in both estimation and evaluation sets. Mean absolute error in runs per dismissal, equally averaging the three splits, fell 8.86 → 8.45 overall, 10.32 → 9.66 below 60 innings and 6.93 → 6.86 above or at 60. Twenty prior dismissals yielded 8.49 overall. This checks consistency across career segments. Some estimates use later innings.

Apply the existing exposure and wicket thresholds to every opponent without the membership restriction. Entirely imputed player records dropped 24 → 0. Median imputed run share fell 6.21% → 2.80%. Three players still have more than half imputed. Removing the restriction changes the scaling endpoints and moves some players substantially. Restoring it alone moves the median 11.5 places and the maximum 135. Broader coverage does not validate the team-year strength proxy. It still includes the focal batter's own results. Rank association with career runs fell from 0.785 to 0.717. Remaining direct experience terms reflect longevity.

## External comparison and regression

The local file has 1,330 January rows from 2002–2026, with no day field. A manually reviewed team and name crosswalk maps 237 of 267 distinct pairs to 234 qualified IDs. Three cases have multiple aliases or teams. Registry labels were checked against [Cricsheet's register](https://cricsheet.org/register/people.csv) and observed teams. This checks local identity consistency and does not independently certify each rating. Unmapped pairs stay unassigned. Darren Bravo maps to DM Bravo only and Ricardo Powell to RL Powell only. Neither Saeed Anwar nor Rahmat Shah supplies a rating to another player.

There were 61 conflicting team–name–year groups in the raw file. After ID mapping, 58 conflicting ID-years comprising 117 records were excluded. The primary target is maximum observed remaining January rating, with the earliest year retained for equal maxima. It is an imperfect proxy for peak rating. 233 of 474 qualified players have this target. The other 241 receive no invented labels. The old 218-player notebook results had a different mapping and split and are unsuitable as a direct baseline.

| Same players, same target | Phase 4 | Phase 5 |
|---|---:|---:|
| Pearson, 233 players | 0.7712 | 0.7410 |
| Spearman, 233 players | 0.7512 | 0.7174 |
| Spearman including conflicting rows, 234 | 0.7454 | 0.7133 |
| Spearman using January years after first observed year through last year, 217 | 0.7550 | 0.7222 |

Agreement fell under each comparison. [ICC describes a moving rating](https://www.icc-cricket.com/rankings/about). The composite summarizes observed careers. Both share cricket inputs. A selected set of January ratings cannot validate a universal ordering.

| Regressor | Phase 4 MAE | Phase 5 MAE | Phase 4 R² | Phase 5 R² |
|---|---:|---:|---:|---:|
| Training mean | 86.05 | 86.05 | −0.016 | −0.016 |
| Linear, runs and average | 48.34 | 48.34 | 0.626 | 0.626 |
| Linear, ten components | 43.30 | 40.48 | 0.686 | 0.724 |
| XGBoost, ten components | 42.39 | 42.55 | 0.684 | 0.689 |

Use identical sorted registry IDs, shuffled five-fold player splits and seed 42. Pool held-out predictions before measuring errors. Each player supplies one label. XGBoost retains 100 trees, depth four, learning rate 0.05, row and column fractions 0.8 and one thread. Its Phase 5 mean training MAE was 14.41 versus 42.55 held out. Linear regression had 37.96 versus 40.48 and lower error on three of five folds. The 2.07-point mean advantage is descriptive. The full-cohort XGBoost JSON is saved separately for research and supplies none of those evaluation predictions.

These regressors fit ICC points on a fixed retrospective feature table. They do not generate leaderboard scores. Population transforms and match histories are shared, features can postdate the rating, and observations were selected by rating availability. The results do not establish future performance, independent external validation or generalization to unseen cricket populations.

## Reproduction and files

Use the existing snapshot and Python 3.14.5 environment. Install requirements-phase5.txt for a fresh research environment. With Phase 4 already built, run from the project root

    python scripts/phase5.py
    python -m unittest discover -s tests -v

The builder verifies Phase 4 components and scores, then writes data/processed/phase5. The raw ICC file must be available locally at data/raw/icc_rankings.csv. Review unseen team and player pairs in scripts/icc_identities.csv before rebuilding a different snapshot. Keep notebook 04 as historical material. It writes old artifacts.

Use comparison.csv for all 474 before/after results, coverage.csv for dates and missingness, scenario_ranks.csv for individual ranges and stability.csv for 65 comparisons. Of these, 19 vary weights, 25 omit one calendar year and six omit one World Cup. Other rows test the baseline and design alternatives. Omissions recompute the cohort, role estimates, scaling and priors with Phase 4 event probabilities fixed. 132 players lose eligibility at least once under annual omission. Blank ranks indicate missing eligibility. Weight tests retain at least nine top-ten players and annual omissions at least eight. These ranges are sensitivity checks, not confidence intervals.

The icc_ tables report conflicts, unmapped pairs, correlations, per-fold metrics and player predictions. inputs.json records SHA-256 hashes. No deployment or live model replacement is involved.
