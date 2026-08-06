
---
title: CricMetric-AI
emoji: 🏏
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8501
pinned: false
---
# CricMetric-AI 🏏

> **Context-Aware ODI Batter Ranking System**  
> Rankings built on context, not just runs.

[![Live Demo](https://img.shields.io/badge/🤗%20HuggingFace-Live%20Demo-blue)](https://huggingface.co/spaces/Durgeshkadiyapu/CricMetric-AI)
[![GitHub](https://img.shields.io/badge/GitHub-CricMetric--AI-green)](https://github.com/Durgeshkadiyapu/CricMetric-AI)

## Overview

CricMetric-AI evaluates every ODI batter across **1.3 million balls** from **2,544 matches** (2002–2026) through three context-aware dimensions that traditional averages cannot capture:

| Component | Weight | What it measures |
|---|---|---|
| **PPI** — Pressure Performance Index | 35% | Performance across 4 specific high-pressure situations |
| **CFS** — Clutch Factor Score | 35% | Match-winning impact using Win Probability Added |
| **ENS** — Era Normalisation Score | 30% | Era-adjusted quality against era-adjusted opposition |

### Key Results
- **#1 Ranked:** V Kohli (80.28) — elite across all three dimensions
- **ICC Validation:** Pearson r = 0.74 against independent ICC ratings (218 batters)
- **XGBoost R²:** 0.59 predicting ICC peak ratings from our features
- **Win Probability Model:** Calibrated Random Forest AUC = 0.85

---

## Architecture

```
CricMetric-AI/
├── data/
│   ├── raw/odis/          # 2,544 Cricsheet CSV files
│   ├── raw/worldcup/      # 265 ICC World Cup CSV files
│   └── processed/         # Parquet + CSV outputs
├── notebooks/
│   ├── 01_data_loading.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_win_probability_model.ipynb
│   └── 04_ranking_model.ipynb
├── app/
│   ├── app.py             # Streamlit dashboard (7 pages)
│   └── agent.py           # LangChain agentic layer
└── requirements.txt
```

---

## Three Pillars

### 🎯 PPI — Pressure Performance Index (35%)

Measures how batters perform in **4 specific high-pressure situations** using **Bayesian shrinkage** for statistical reliability:

| Situation | Filter | Metric |
|---|---|---|
| S1 Early Collapse | 3+ wickets down, first 20 overs | Bayesian avg + SR + volume |
| S2 Death Chase | Overs 30–50, chasing 250+ | Bayesian SR + win% + runs/innings |
| S3 World Cup | ICC World Cup matches | Bayesian avg + consistency |
| S4 Chase Recovery | Early wickets in won chases | Bayesian SR + runs/innings |

**Key design decision:** All thresholds derived statistically (percentiles of actual distributions) — no arbitrary values anywhere.

### ⚡ CFS — Clutch Factor Score (35%)

Measures whether a batter's performance **actually translates to wins**:

- **C1 Win Probability Added (WPA):** Self-trained Random Forest (AUC 0.85) computes win probability at every ball. WPA = change in win probability during each batter's innings. Combined score = 60% total WPA + 40% Bayesian avg WPA
- **C2 Match-Winning Ratio:** Frequency of being top scorer in wins, baseline-adjusted for team strength (corrects for "playing in a dominant team" bias)
- **C3 Dominance Score:** Contribution share vs team batting total using scaling thresholds (25%/30%/35%/40% for <100/100-200/200-300/300+ totals)

### 📈 ENS — Era Normalisation Score (30%)

Adjusts for the fact that **300 in 2003 ≠ 300 in 2023**:

- **Era-adjusted average:** Player average normalised against yearly league scoring rate
- **Career volume:** Log-scaled career runs (prevents one extreme outlier from dominating)
- **Opposition quality:** Era-adjusted bowling economy + strike rate, restricted to ICC Full Members (removes Associate nation inflation)

---

## Methodology Highlights

### Bayesian Shrinkage (replaces hard thresholds)
Instead of excluding batters below arbitrary sample-size cutoffs, we apply:
```
bayesian_metric = (observed + k × league_average) / (n + k)
```
Low sample → pulled toward mean. High sample → stays near observed. All 475 qualified batters retained.

### Win Probability Model
- Algorithm: Calibrated Random Forest (isotonic calibration)
- Features: innings, over, cumulative runs/wickets, balls remaining, runs remaining, RRR, current RR
- Training: 1,349,408 balls, 80/20 split
- AUC: 0.8488
- Sanity-checked against real cricket scenarios (e.g. need 5 off 12 with 1 wicket = 77.5%)

### ICC Validation
- Manually compiled year-by-year ICC Top 50 ODI batting rankings (Jan 1, 2002–2026)
- Name matching: last name + first initial (avoids surname collision bugs)
- 218 of 475 batters accurately matched
- Pearson r = 0.74, Spearman r = 0.71 (p < 0.000001)

### No-Result & D/L Match Fix
- Extracted `outcome`, `match_winner`, `dl_method` from Cricsheet metadata
- Excluded 101 no-result matches from all win/loss calculations
- Used metadata winner for 219 D/L matches (instead of incorrect score comparison)

---

## Dashboard — 7 Pages

| Page | Description |
|---|---|
| 🏠 Overview | Project explanation, methodology, validation metrics |
| 🏆 Rankings | Top 475 batters with filters and score breakdown |
| 🔍 Player Profile | Deep dive with radar chart and SHAP explanation |
| ⚔️ Head to Head | Side-by-side comparison of any 2 batters |
| ⭐ Player Similarity | Cosine similarity network across 475 batters |
| 📊 Era Explorer | Scoring trends and era difficulty across 2002–2026 |
| 🤖 AI Assistant | LangChain agent with 7 tools + ChromaDB RAG |

---

## AI Agent

Powered by **LangChain** with **Groq Llama3** and **7 callable tools**:

```python
tools = [
    stats_fetcher,          # Query any player's complete stats
    ranking_tool,           # Get top N by any metric
    shap_explainer_tool,    # Explain ranking drivers via SHAP
    head_to_head_tool,      # Compare any 2 players
    similarity_tool,        # Find similar batters
    era_comparator,         # Era difficulty analysis
    player_knowledge_search # RAG on 475 player cards (ChromaDB)
]
```

Example queries:
- *"Why does Kohli rank above Tendulkar?"*
- *"Who are the top 5 death chase specialists?"*
- *"Was 2003 a harder scoring era than 2015?"*

---

## Final Rankings (Top 10)

| Rank | Batter | Score | PPI | CFS | ENS |
|---|---|---|---|---|---|
| 1 | V Kohli | 80.28 | 76.52 | 90.19 | 73.10 |
| 2 | RG Sharma | 70.93 | 66.74 | 75.93 | 70.00 |
| 3 | AB de Villiers | 68.82 | 69.37 | 65.36 | 72.22 |
| 4 | KC Sangakkara | 65.59 | 62.60 | 64.32 | 70.56 |
| 5 | MS Dhoni | 61.17 | 61.62 | 52.99 | 70.19 |
| 6 | Babar Azam | 59.67 | 48.19 | 63.23 | 68.92 |
| 7 | Q de Kock | 58.96 | 45.86 | 64.91 | 67.31 |
| 8 | TM Dilshan | 58.95 | 49.00 | 62.34 | 66.60 |
| 9 | HM Amla | 58.76 | 45.07 | 63.77 | 68.88 |
| 10 | SR Tendulkar | 58.61 | 45.88 | 60.51 | 71.26 |

---

## Setup

```bash
git clone https://github.com/Durgeshkadiyapu/CricMetric-AI
cd CricMetric-AI
pip install -r requirements.txt

# Download Cricsheet ODI data to data/raw/odis/
# Run notebooks in order: 01 → 02 → 03 → 04

# Launch dashboard
streamlit run app/app.py
```

**Environment variables** (`.env`):
```
GROQ_API_KEY=your_groq_api_key
```

---

## Tech Stack

```
Data:        Pandas, NumPy, PyArrow (Parquet)
ML:          Scikit-learn, XGBoost, SHAP
Dashboard:   Streamlit, Plotly
Agent:       LangChain, Groq, ChromaDB, Sentence-Transformers
Validation:  SciPy, ICC Rankings (manual compilation)
```

---

## Known Limitations

- Dataset starts 2002 — pre-2002 careers (Tendulkar 1989–2001, Lara) underrepresented
- No ball-by-ball data for rain-affected/abandoned matches
- Rising star trajectory model removed — insufficient career data for 2019+ debutants
- No live data feed — historical analysis only
- Player birth dates not available in Cricsheet (affects age-based analysis)

---

## Author

**Kadiyapu Durgesh Kumar**  
B.Tech CSE (AI & ML Minor) — VIT-AP University, Amaravati (2028)  

*Targeting Full Stack AI Engineer roles | github.com/Durgeshkadiyapu*
