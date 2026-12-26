# Phase 5C | Batting appearances and evidence coverage

> Historical research record. Release status refers to this phase. See the [current local workflow and results](README.md).

The research candidate at data/processed/phase5 uses the corrected innings counts. The Phase 4 and Phase 5 reports describe earlier snapshots. Historical application data and the dashboard remain unchanged. No weights, selection rules or player-specific adjustments changed.

## Who counts as having batted?

The unit is a registry ID in one recorded regulation innings of one match. Take the union of striker IDs, non-striker IDs and both dismissal slots. Count each once even if a player changes ends or returns after retiring hurt. This is inferred batting participation. A named squad member who never entered does not count. A partner can finish on zero balls without being dismissed. A run-out or timed-out player can have zero balls and one dismissal.

| Measure | Denominator or inclusion |
|---|---|
| Batting average | Actual dismissals. No dismissal gives an undefined raw average. Never add an out or delivery to represent participation. |
| Qualification and era exposure | Recorded non-wide balls faced. The 75th percentile among players with positive exposure still gives 582 balls. |
| S1, S2, S4 | Require an actual non-wide delivery faced in the specified situation. S4 remains conditional on winning. |
| S3 World Cup | Every observed World Cup batting innings counts for experience and frequency of 30+. A zero-ball not-out adds neither runs nor dismissals to the average. |
| C1 WPA | Count only innings with an individually credited event. No partner delivery is assigned to the batter. |
| C2 | Include observed batting appearances with a decisive result for the leadership comparison where entry can be inferred. Positive top scores share tie credit. The team-adjusted win term requires leadership credit. |
| C3 | Include appearances with positive team off-bat totals for experience. Role estimates require usable entry information. |
| ENS | Career runs, actual outs and balls are unchanged. Opponent fallback means use the corrected innings population. |

The corrected state contains 44,861 batting appearances and 1,904 batting IDs, including seven IDs previously absent. The added 402 appearances include 90 for 55 qualified players. Eleven of those were World Cup appearances across ten qualified players. The 474 qualified batters now have 32,404 recorded innings, including 132 with zero balls faced. Of those, 90 were undismissed appearances solely as partner. One observed start date changed. MG Johnson's first batting record is now 26 February 2006 rather than 16 September 2006.

## Coverage and missing evidence

The snapshot spans 27 June 2002 to 10 June 2026, with partial years at both ends. It contains 2,544 ODIs and 265 World Cup matches. Only 2,032 matches have unambiguous win-probability states. The source contains no Afghanistan matches. [Cricsheet describes this omission](https://cricsheet.org/downloads/). Coverage also affects opposing batters. An observed first or last batting date is not necessarily a debut or retirement. Report dataset statistics with the period and sample size. Never infer absent deliveries from career totals.

Read coverage.csv by batter_id. first and last are observed batting dates, entry_known counts appearances usable for role estimation, zero_ball_innings counts appearances without a non-wide delivery faced and partner_only_not_out counts the undismissed subset that never appeared as striker. Three appearances lack a usable entry group. They remain in batting totals. imputed_run_share reports opponent-quality fallback exposure. Three players still have more than half their run exposure imputed. Rating, Year and Month describe the maximum usable observed January ICC rating. Missing ratings mean no usable target.

| Context | Batters with no observed opportunity |
|---|---:|
| S1 early collapse | 43 |
| S2 contested chase | 51 |
| S3 World Cup | 153 |
| S4 winning recovery | 117 |

The four counts overlap. Of 474 players, 232 have evidence in all four, 148 lack one, 71 lack two, 18 lack three and five lack all four. The per-player counts s1_innings through s4_innings and missing_ppi_contexts identify these cases. Zero observations lead to the pooled prior with no experience credit. S3 is 29.49 for batters with no World Cup appearances. SK Patel, PJ Hughes, C Tear, Sharjeel Khan and AB Barath receive PPI 31.33 entirely from fallback estimates. Present them as having insufficient observed pressure evidence. Their numeric index values are not observed pressure performance.

## Before and after

Compared with the frozen Phase 5 candidate, 318 rounded scores changed, with a maximum absolute difference of 0.17. There were 32 upward and 37 downward movements and 405 unchanged ranks. The largest move was six places. The first 32 positions were unchanged. Changes outside the 55 affected players arise through shared priors, reference groups, imputation and normalization. Runs, balls, dismissals, raw averages, WPA, qualification, ICC targets and player folds agree with the prior snapshot. The role comparison on held-out players now has a late-minus-early gap of +0.54 percentage points for top credit and +0.72 for dominance. Average error across career thirds changes from 8.85 raw to 8.44 with the ten-dismissal prior.

| Same 233 ICC targets and five player folds | Before | Corrected |
|---|---:|---:|
| Composite Spearman | 0.71741 | 0.71747 |
| Linear MAE | 40.4842 | 40.4763 |
| Linear R² | 0.72350 | 0.72355 |
| XGBoost MAE | 42.5524 | 42.5127 |
| XGBoost R² | 0.68868 | 0.69114 |

The small differences are descriptive. These checks evaluate retrospective features and selected January targets, not future performance. No model choice was changed. The 19 weight variations retain at least nine of the top ten. Annual and World Cup omissions retain at least eight. A total of 132 players lose eligibility under one or more year exclusions. The 330 longevity comparisons continue to support retaining the existing formula. Mean annual rank movement is 7.25 places versus 7.38 when ten ENS percentage points move from runs to matched-scale log innings. Mean World Cup movement is 5.71 versus 5.83.

The final-over diagnostic now includes deliveries starting with 294–299 completed legal balls in a standard chase. The previous post-delivery filter included the ball completing over 49. Terminal chase outcomes remain excluded. The grouped diagnostic covers 1,347 states instead of 1,718, candidate Brier loss 0.06978 versus 0.07283 previously. The chronological diagnostic covers 243 states instead of 310, Brier 0.06770 versus 0.07413. The populations differ. All other win-probability diagnostics and all event credits are unchanged.

## Rebuild

Use the existing Phase 5 environment with requirements-phase5.txt and local raw inputs. Run from the repository root.

    python scripts/build_state.py
    python scripts/ranking.py
    python scripts/phase5.py
    python -m unittest discover -s tests -v

Use these commands when the matching Phase 3 outputs exist. For a new delivery snapshot, run scripts/evaluate_wp.py and scripts/report_wp.py after building state and before ranking. This correction leaves deliveries unchanged. Reuse the original match folds. See STATE.md and WP_VALIDATION.md for the source layout and eligibility policy. The candidate and validation results stay separate from the historical release.
