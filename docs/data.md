# Match data and batting appearances

The input is the [Cricsheet Original CSV format](https://cricsheet.org/format/csv_original/), one men's ODI per match ID in data/raw/odis. Place the corresponding World Cup subset in data/raw/worldcup. Its filenames supply a membership flag, never additional deliveries. Use the same snapshot for comparisons. The state tests use specific historical match files. Keep the raw match directories available when running the full test suite.

## Tables in data/processed/state

- **matches.csv** has one row per match. Dates use the first listed day. Final recorded target runs and target balls are metadata, not available at every earlier point in the match. Overs use cricket notation, so 26.1 is 157 legal balls. Team totals include pre- and post-innings penalties outside delivery records. Missing innings are blank. A tie stays a tie even when an eliminator is recorded.
- **deliveries.parquet** retains every recorded event in source order. Use match_id, innings and delivery as the key. over_num and ball_num describe the source sequence, not a legal-ball clock. Use regulation for innings 1 and 2. The match winner and batting_team_won are outcomes. Ties, no-results and super overs have null binary labels. Never include labels, exclusion reasons, innings_end or identifiers in predictors. Use an explicit predictor list.
- **batting.csv** aggregates regulation runs, balls and actual dismissals by registry ID across all outcomes. Averages are null for no dismissals. The primary display name is the most frequent striker or partner label, breaking ties alphabetically. Aliases are for inspection. Labels can refer to more than one person. Read all IDs as strings. A non-striker dismissed without facing a ball can have zero balls and one dismissal.

## State semantics

runs_before, wickets_before and legal_before describe the state immediately before an event. cumulative_runs, cumulative_wickets and balls_bowled are post-event values. Wides and no-balls consume no legal ball. The historical batting convention excludes wides from balls faced and includes no-balls. Delivery extras already include on-delivery penalty runs. Separate pre-innings penalties enter the starting state, post-innings penalties enter only the match table total. No batter is credited with them.

wickets_on_ball counts team dismissals, including run-outs and timed out, excluding retired hurt. Use dismissed_id and second_dismissed_id to attribute dismissals. player_dismissed and wicket_type preserve the original CSV fields. bowler_wickets excludes team-only dismissals. No attribution of win probability is computed here.

state_eligible is a conservative coverage flag for later evaluation. A standard match requires an official binary result, no D/L, a known unrevised chase target and full quota, a consistent recorded over clock, and no off-delivery penalties. Exclude an entire match when a revised quota's effective time or an inconsistent over sequence cannot be reliably reconstructed. The match table records all applicable reasons. target is populated only in eligible second innings. Remaining runs and balls are nullable. Over-count discrepancies may reflect genuine umpiring or source anomalies. This rule trades coverage for certainty and is not evidence that every excluded row is unusable. All records remain available for descriptive purposes. Report the excluded population in subsequent model evaluation.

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
