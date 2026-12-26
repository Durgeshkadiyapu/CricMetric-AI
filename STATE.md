# Corrected ODI data layer

[Phase 5C](PHASE5C.md) adds an innings column in batting.csv. Count one regulation batting appearance per match, innings and ID seen at either end or in either dismissal slot, including partners who finish without facing a delivery.

Use Python with pandas and PyArrow. Run from the repository root with the same environment for both commands.

```sh
python scripts/build_state.py
python -m unittest discover -s tests -v
```

Notebook 01 calls the same builder and uses matplotlib and seaborn for exploratory charts. The input is the [Cricsheet Original CSV format](https://cricsheet.org/format/csv_original/), one men's ODI per match ID in data/raw/odis. Place the corresponding World Cup subset in data/raw/worldcup. Its filenames supply a membership flag, never additional deliveries. Use the same snapshot for comparisons. The regression tests include specific historical match fixtures. No network, agent, model training or credentials are required.

## Tables in data/processed/state

- **matches.csv** has one row per match. Dates use the first listed day. Final recorded target runs and target balls are metadata, not available at every earlier point in the match. Overs use cricket notation, so 26.1 is 157 legal balls. Team totals include pre- and post-innings penalties outside delivery records. Missing innings are blank. A tie stays a tie even when an eliminator is recorded.
- **deliveries.parquet** retains every recorded event in source order. Use match_id, innings and delivery as the key. over_num and ball_num describe the source sequence, not a legal-ball clock. Use regulation for innings 1 and 2. The match winner and batting_team_won are outcomes. Ties, no-results and super overs have null binary labels. Never include labels, exclusion reasons, innings_end or identifiers in predictors. Use an explicit predictor list.
- **batting.csv** aggregates regulation runs, balls and actual dismissals by registry ID across all outcomes. Averages are null for no dismissals. The primary display name is the most frequent striker or partner label, breaking ties alphabetically. Aliases are for inspection. Labels can refer to more than one person. Read all IDs as strings. A non-striker dismissed without facing a ball can have zero balls and one dismissal.

## State semantics

runs_before, wickets_before and legal_before describe the state immediately before an event. cumulative_runs, cumulative_wickets and balls_bowled are post-event values. Wides and no-balls consume no legal ball. The historical batting convention excludes wides from balls faced and includes no-balls. Delivery extras already include on-delivery penalty runs. Separate pre-innings penalties enter the starting state, post-innings penalties enter only the match table total. No batter is credited with them.

wickets_on_ball counts team dismissals, including run-outs and timed out, excluding retired hurt. Use dismissed_id and second_dismissed_id to attribute dismissals. player_dismissed and wicket_type preserve the original CSV fields. bowler_wickets excludes team-only dismissals. No attribution of win probability is computed here.

state_eligible is a conservative coverage flag for later evaluation. A standard match requires an official binary result, no D/L, a known unrevised chase target and full quota, a consistent recorded over clock, and no off-delivery penalties. Exclude an entire match when a revised quota's effective time or an inconsistent over sequence cannot be reliably reconstructed. The match table records all applicable reasons. target is populated only in eligible second innings. Remaining runs and balls are nullable. Over-count discrepancies may reflect genuine umpiring or source anomalies. This rule trades coverage for certainty and is not evidence that every excluded row is unusable. All records remain available for descriptive purposes. Report the excluded population in subsequent model evaluation.

## Release boundary

The historical master Parquet, ranking files, application and model artifacts are unchanged. [Notebook 03 evaluation](WP_VALIDATION.md) writes to its own directory. [Notebook 02](RANKING.md) builds separate candidate rankings. Notebook 04 still uses historical logic. This data preparation step does not generate new PPI, CFS, ENS, WPA or ICC model results. Compare the outputs with the frozen baseline before switching consumers.
