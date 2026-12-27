# How the batting index works

Each batter needs 582 recorded balls faced to qualify. The threshold comes from the 75th percentile of positive ball counts. The [participation rules](data.md) explain how an innings can count even when a batter faces no deliveries.

```
score = round(0.35 * PPI + 0.35 * CFS + 0.30 * ENS, 2)
```

| Pillar | Weight | Components within the pillar |
|---|---:|---|
| Pressure Performance Index (PPI) | 35% | Early collapse 25%, contested chase 30%, World Cup 25%, winning chase recovery 20% |
| Clutch Factor Score (CFS) | 35% | Individual win probability added 40%, top-score impact 35%, dominance 25% |
| Era Normalisation Score (ENS) | 30% | Era-adjusted average 35%, log run volume 30%, opposition quality 35% |

Round the weighted sum to two decimals. Rank equals one plus the number of higher rounded scores. Equal scores share a position. An unobserved pressure situation receives a pooled estimate.

The weights express a judgement about how much each aspect of batting should count. Run volume enters through a logarithm, so the same extra 1,000 runs add less for a veteran. A player's appearances also affect the reliability of the estimates. The score gives no fixed bonus for caps, which would require complete career records.

## Pressure and batting position

**S2.** Use eligible chase deliveries from over 31, excluding wides, with pre-delivery batting-team win probability from 20% to 80% inclusive. Keep the original scoring terms and priors. This captures competitive states, including low-target chases. It deliberately excludes many extreme situations and cannot measure psychological pressure. The original target of 250 selected 98,176 deliveries. The probability rule selects 47,939, retaining 30,565 and including 17,374 previously missed. The reduction in sample size matters. In the sensitivity analysis, 10–90% and 30–70% windows each retain nine top-ten players, with median moves of four and five. The bounds are design choices. The retrospective probability model has calibration limitations and can use later matches for training. S4 still measures recovery conditional on winning.

**C2 and C3.** Infer entry from first appearance at either end. Use positions 1–2, 3–4, 5–7 and 8+, excluding ambiguous entries from relative rates. Three qualified batter innings lacked a usable entry. Fit separate additive linear adjustments for top-score share in decisive innings and dominance in positive off-bat team totals. Subtract each player's mean from the outcomes and position and innings indicators before fitting. This estimates effects using changes within a player, avoiding differences in average player ability across roles. Each scoring reference excludes the focal player. Center the fitted position and innings effects at the other players' observed mix and add their pooled outcome mean. Use this as a linear benchmark. It need not be bounded like a probability.

Sum actual minus benchmark and divide by eligible opportunities plus 15 for leadership or 30 for dominance. This shrinks small residual samples toward zero. C2 combines 60% existing team-adjusted win excess and 40% relative leadership, replacing the raw top-score count. C3 combines 80% relative dominance with 20% experience. The C2 change affects both position and volume. The raw top-score count and career average remain available.

## Individual win probability added

Each match belongs to one of five folds. For each test fold, three other folds fit the models and the reserved calibration fold stays unused. A separate 2002–2018 fit evaluates 2022–2025. The ranking uses only retrospective held-out probabilities. These can use later years. Each fit excludes all deliveries from its own test matches. Final chase outcomes enter only as the observed terminal probability after the final event. They are excluded from fitting and performance metrics.

The opening probability is calculated from the state before the first event. Subsequent changes use consecutive probabilities in the same innings. Attribute legal, no-extra ordinary balls and clear single bowler dismissals of the striker to that striker. Extras, run-outs, multiple dismissals, retirements and ambiguous events remain team contributions. These conventions avoid assigning blame when individual responsibility cannot be identified. A partner's delivery never enters another batter's individual sum.

- 1,077,679 of 1,122,569 eligible events received striker attribution. The other 44,890 account for 6.41% of absolute probability movement. All 72 clean opening-ball dismissals received negative credit.
- Each of 4,064 innings reconciles player sums plus team residual to closing minus opening probability within 1e−10. Across the innings break, the two estimates differ by 9.47 percentage points on average in absolute terms, with a maximum of 48.84. This transition is stored separately as reset_to_chase and never assigned to a player. The models are not continuous across innings.
- WPA is signed, descriptive and dependent on match opportunities. One unit is 100 probability points accumulated over events. It is neither a literal win count nor a causal effect. A raw total and its normalized C1 score are different quantities.

The [baseline calculation](../scripts/ranking.py) builds the event ledger. The [ranking evaluation](../scripts/evaluate_rankings.py) applies the contested-chase and role adjustments. See [validation](validation.md) for the model choice and sensitivity tests.
