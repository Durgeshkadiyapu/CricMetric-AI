# Reproducing CricMetric AI

## Run the dashboard

Use Python 3.11. If the Windows py launcher is missing, use the full path to each Python executable for environment creation. Commands use PowerShell from the repository root. On other platforms use the corresponding environment's bin/python.

~~~powershell
py -3.11 -m venv .venv-app
.\.venv-app\Scripts\python -m pip install -r requirements.txt
.\.venv-app\Scripts\python -m pip check
.\.venv-app\Scripts\python -m streamlit run app/app.py
~~~

The app requires the Python files under app, scripts/icc_identities.csv and all six files under data/processed/dashboard. The manifest contains the fitted Ridge parameters and SHA-256 checks for the four tables and XGBoost model. Restart Streamlit after replacing a snapshot. No raw data, historical pickle files or API key are required to browse the app or ask standard questions.

The assistant uses eight tools. Exact names and reviewed aliases resolve to player IDs. Shared surnames prompt for clarification. Unusual single-player phrasing can optionally use Groq for tool routing when GROQ_API_KEY is provided privately. Generated text does not provide statistics. Unsupported questions may require rephrasing. Named cards use exact ID retrieval. Topic search uses cached sentence-transformers/all-MiniLM-L6-v2 or local TF-IDF if the embeddings are unavailable. Chroma stores the cards except on Windows Python 3.11, where a reproducible native upsert crash requires LangChain’s in-memory store. Those retrieval modes can return different topic matches. The Dockerfile copies only the runtime files and contains no preloaded model cache. Never include credentials in source or image files.

## Rebuild the research snapshot

Use a separate Python 3.14.5 environment with requirements/research.txt. Rebuilding replaces generated outputs. Use a separate working copy to preserve current results. Keep these inputs available.

* data/raw/odis/*.csv contains the [Cricsheet Original CSV](https://cricsheet.org/format/csv_original/) files, one per match ID. The filenames in data/raw/worldcup/*.csv select the World Cup subset. See [state construction](data.md).
* data/raw/icc_rankings.csv contains the January records. Keep the reviewed team and player crosswalk in scripts/icc_identities.csv.
* data/processed/master_player_features.csv is the historical 475-row comparison input. Keep it separate from the generated dashboard. A public clone without the matching raw snapshot cannot reproduce the published numbers from scratch.

~~~powershell
py -3.14 -m venv .venv-research
$p = ".\.venv-research\Scripts\python.exe"
& $p -m pip install -r requirements/research.txt
& $p -m pip check
& $p scripts/build_state.py
& $p scripts/evaluate_wp.py
& $p scripts/report_wp.py
& $p scripts/ranking.py
& $p scripts/evaluate_rankings.py
& $p scripts/prepare_dashboard.py
& $p scripts/compare_icc.py data/processed/rankings/icc_folds.csv
& $p -m unittest discover -s tests -v
~~~

Stop on any error. The evaluation uses one BLAS thread for the float32 logistic fit and deterministic tree ordering for probability averaging. It trains forests and logistic models across eight split plans and can take considerable time. The comparison uses ten five-fold partitions, seeds 42–51. Outcome tables, folds, calibration and reconciliation checks live under data/processed/{state,wp_evaluation,ranking_review,rankings}. The dashboard reads only the compact export. The first three notebooks use the same pipeline. For exploratory plots, install matplotlib and seaborn in your notebook environment. Notebook 04 reads the published snapshot directly.

Run both UI suites with the serving interpreter. The independent Ridge refit requires the local rankings table. Research-only environments skip optional UI and agent tests. The chat tests run offline.

~~~powershell
.\.venv-app\Scripts\python -m unittest discover -s tests -p test_dashboard.py -v
.\.venv-app\Scripts\python -m unittest discover -s tests -p test_chat.py -v
~~~

## Historical comparison

The CSVs directly under `data/processed/` belong to the original analysis. The dashboard reads only `data/processed/dashboard/`. The [original ranking experiment](https://github.com/Durgeshkadiyapu/CricMetric-AI/blob/cbeedd1a15568abacfc8364312d4c05f6d5d544d/notebooks/04_ranking_model.ipynb) and [experiment records](https://github.com/Durgeshkadiyapu/CricMetric-AI/tree/cbeedd1a15568abacfc8364312d4c05f6d5d544d) remain in Git history.
