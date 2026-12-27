# CricMetric AI

[Live dashboard](https://huggingface.co/spaces/durgeshkadiyapu123/CricMetric-AI) | [Methodology](docs/methodology.md) | [Validation](docs/validation.md) | [Reproduce the analysis](docs/reproduction.md)

How much does a batter contribute when a chase is still in the balance? CricMetric uses ball-by-ball records from 2,544 men's ODIs to rank 474 batters by pressure performance, match impact and era-adjusted batting record.

## Reading a rank

Daryl Mitchell ranks eighth and MS Dhoni thirteenth in this sample. The three component scores show why.

| Batter | Pressure (35%) | Clutch (35%) | Era (30%) | Score |
|---|---:|---:|---:|---:|
| DJ Mitchell | 50.93 | 62.72 | 67.49 | 60.02 |
| MS Dhoni | 47.56 | 53.89 | 72.09 | 57.13 |

Dhoni leads on the era component by 4.60 points. After weighting, that gives him a 1.38-point advantage. Mitchell gains 3.09 points on clutch and 1.18 on pressure, leaving a 2.89-point lead. The [ranking notebook](notebooks/04_rankings.ipynb) lets you check the arithmetic for every player.

The [data](docs/data.md) covers 27 June 2002 to 10 June 2026, with gaps including Afghanistan matches and parts of some careers. A batter needs 582 recorded balls faced to qualify. Interpret the rankings within this sample.

## Where machine learning enters

Logistic regression estimates win probability before and after a delivery. Each scored match is held out during fitting. A batter gets credit for attributable changes on their own deliveries. Ambiguous events stay in a team residual.

The innings models achieved **0.807 ROC AUC** on 447 matches from 2022-2025. The batting index had **0.741 Pearson correlation** with peak observed January ICC ratings for 233 players. The dashboard keeps the ICC prediction and its explanation separate from the ranking formula.

## Run locally

Use Python 3.11 from the repository root. The dashboard includes its data and works without an API key.

```sh
python -m venv .venv-app
# Activate with .\.venv-app\Scripts\Activate.ps1 on Windows
# or source .venv-app/bin/activate on macOS and Linux
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
```

Built by [Kadiyapu Durgesh Kumar](https://github.com/Durgeshkadiyapu).
