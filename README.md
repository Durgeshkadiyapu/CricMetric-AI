---
title: CricMetric-AI
emoji: 🏏
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8501
pinned: false
---

# CricMetric AI 🏏

A retrospective ODI batting index built from recorded deliveries. The seven-page Streamlit app uses a local snapshot. The [hosted release](https://huggingface.co/spaces/durgeshkadiyapu123/CricMetric-AI) and [public repository](https://github.com/Durgeshkadiyapu/CricMetric-AI) may show earlier results.

## What the index measures

The snapshot covers 2,544 recorded matches and 1,349,408 delivery events from 27 June 2002 to 10 June 2026. The sample excludes Afghanistan matches and some careers are incomplete. The 474 qualified batters faced at least 582 non-wide balls, the integer 75th percentile among batters with a ball faced. Counts refer to recorded batting appearances, including zero-ball appearances at either end. They cannot establish total caps or official debut dates.

| Pillar | Weight | Components within the pillar |
|---|---:|---|
| Pressure Performance Index (PPI) | 35% | Early collapse 25%, contested chase 30%, World Cup 25%, winning chase recovery 20% |
| Clutch Factor Score (CFS) | 35% | Individual win probability added 40%, top-score impact 35%, dominance 25% |
| Era Normalisation Score (ENS) | 30% | Era-adjusted average 35%, log run volume 30%, opposition quality 35% |

Round the weighted sum to two decimals. Rank equals one plus the number of higher rounded scores. Equal scores share a position. An unobserved pressure situation receives a pooled estimate. See [participation and evidence](PHASE5C.md) and [attribution](RANKING.md) for assumptions. The early phase reports document earlier experiments. The scripts and this snapshot supersede notebook outputs and historical release tables.

### Current top ten

| Rank | Batter | Score |
|---:|---|---:|
| 1 | V Kohli | 79.90 |
| 2 | AB de Villiers | 69.13 |
| 3 | KC Sangakkara | 68.61 |
| 4 | RG Sharma | 67.09 |
| 5 | SR Tendulkar | 60.90 |
| 6 | LRPL Taylor | 60.74 |
| 7 | Shakib Al Hasan | 60.56 |
| 8 | DJ Mitchell | 60.02 |
| 9 | A Symonds | 59.35 |
| 10 | Babar Azam | 58.47 |

### Model evaluation

* Win probability uses match-disjoint folds for attribution. A separate chronological check on 2022–25 gives ROC AUC 0.807 for the innings logistic model. A random delivery split serves only as a leakage diagnostic. The [earlier evaluation](WP_VALIDATION.md) reports a different logistic specification. WPA leaves unassigned events in a residual.
* The fixed index has Pearson r = 0.741 against 233 players' highest usable January ICC ratings. Standardized Ridge regression with alpha 1 on ten scored features has five-fold pooled MAE 40.39 rating points and R² 0.724. Ordinary linear regression scores 40.48 MAE and XGBoost 42.51. The same benchmark informed selection. Shared match history and full-period features can postdate the target. These results measure retrospective agreement and do not demonstrate forecasting performance.
* The player profile explains the weighted formula separately from the full-sample Ridge estimate and optional XGBoost Tree SHAP chart. Neither fitted model sets player ranks. Use XGBoost 3.2.0 in both environments. The 2.0.3 reader silently lost the fitted intercept for this model. The app uses native Tree SHAP contributions and tests the stored prediction reference as well as additivity. Similarity uses cosine proximity over the ten scored features.

## Run the dashboard

Use Python 3.11 and the current local source tree. If the Windows py launcher is missing, use the full path to each Python executable for environment creation. Commands use PowerShell from the repository root. On other platforms use the corresponding environment's bin/python.

~~~powershell
py -3.11 -m venv .venv-app
.\.venv-app\Scripts\python -m pip install -r requirements.txt
.\.venv-app\Scripts\python -m pip check
.\.venv-app\Scripts\python -m streamlit run app/app.py
~~~

The app requires the Python files under app, scripts/icc_identities.csv and all six files under data/processed/dashboard. The manifest contains the fitted Ridge parameters and SHA-256 checks for the four tables and XGBoost model. Restart Streamlit after replacing a snapshot. No raw data, historical pickle files or API key are required to browse the app or ask standard questions.

The assistant uses eight tools. Exact names and reviewed aliases resolve to player IDs. Shared surnames prompt for clarification. Unusual single-player phrasing can optionally use Groq for tool routing when GROQ_API_KEY is provided privately. Generated text does not provide statistics. Unsupported questions may require rephrasing. Named cards use exact ID retrieval. Topic search uses cached sentence-transformers/all-MiniLM-L6-v2 or local TF-IDF if the embeddings are unavailable. Chroma stores the cards except on Windows Python 3.11, where a reproducible native upsert crash requires LangChain’s in-memory store. Those retrieval modes can return different topic matches. The Dockerfile copies only the runtime files and contains no preloaded model cache. Never include credentials in source or image files.

## Rebuild the research snapshot

Use a separate Python 3.14.5 environment with requirements-phase5.txt (includes requirements-wp.txt). Rebuilding replaces generated outputs. Use a separate working copy to preserve current results. Keep these inputs available.

* data/raw/odis/*.csv contains the [Cricsheet Original CSV](https://cricsheet.org/format/csv_original/) files, one per match ID. The filenames in data/raw/worldcup/*.csv select the World Cup subset. See [state construction](STATE.md).
* data/raw/icc_rankings.csv contains the January records. Keep the reviewed team and player crosswalk in scripts/icc_identities.csv.
* data/processed/master_player_features.csv is the historical 475-row comparison input. Keep it separate from the generated dashboard. A public clone without the matching raw snapshot cannot reproduce the published numbers from scratch.

~~~powershell
py -3.14 -m venv .venv-research
$p = ".\.venv-research\Scripts\python.exe"
& $p -m pip install -r requirements-phase5.txt
& $p -m pip check
& $p scripts/build_state.py
& $p scripts/evaluate_wp.py
& $p scripts/report_wp.py
& $p scripts/ranking.py
& $p scripts/phase5.py
& $p scripts/prepare_dashboard.py
& $p scripts/compare_icc.py data/processed/phase5/icc_folds.csv
& $p -m unittest discover -s tests -v
~~~

Stop on any error. The evaluation uses one BLAS thread for the float32 logistic fit and deterministic tree ordering for probability averaging. It trains forests and logistic models across eight split plans and can take considerable time. The comparison uses ten five-fold partitions, seeds 42–51. Outcome tables, folds, calibration and reconciliation checks live under data/processed/{state,wp_evaluation,ranking_review,phase5}. The dashboard reads only the compact export. The notebooks document earlier experiments. Some write historical artifacts, so keep them separate from this rebuild.

Run both UI suites with the serving interpreter. The independent Ridge refit requires the local phase5 table. Research-only environments skip optional UI and agent tests. The chat tests run offline.

~~~powershell
.\.venv-app\Scripts\python -m unittest discover -s tests -p test_dashboard.py -v
.\.venv-app\Scripts\python -m unittest discover -s tests -p test_chat.py -v
~~~

## Author

**Kadiyapu Durgesh Kumar**
B.Tech CSE (AI & ML Minor) — VIT-AP University, Amaravati (2028)
[GitHub](https://github.com/Durgeshkadiyapu)
