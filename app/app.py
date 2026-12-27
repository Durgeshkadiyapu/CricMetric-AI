import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sys
import re
from pathlib import Path
APP_DIR = str(Path(__file__).resolve().parent)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)
from config import COMPONENT_LABELS, COMPARISON_METRICS, top_with_ties, active_in_era, evidence, icc_effects, icc_caption, leaderboard, ranking_reason, score_gap, snapshot
# ─── PAGE CONFIG ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CricMetric AI",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── GLOBAL CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg-base:       #080C16;
    --bg-surface:    #0E1525;
    --bg-raised:     #141D2E;
    --bg-highlight:  #1A2540;
    --accent-teal:   #00D4AA;
    --accent-orange: #FF6B35;
    --accent-blue:   #4A9EFF;
    --text-primary:  #F0F4FF;
    --text-secondary:#8892A4;
    --text-muted:    #94A3B8;
    --border:        #1E2A3E;
    --border-bright: #2A3A55;
    --positive:      #00D4AA;
    --negative:      #FF4757;
    --font-body:     'Inter', sans-serif;
    --font-mono:     'JetBrains Mono', monospace;
    --radius-sm:     6px;
    --radius-md:     10px;
    --radius-lg:     16px;
}
[data-testid="stSidebar"][aria-expanded="true"] > div:first-child {
    width: 280px;
}
[data-testid="stSidebar"][aria-expanded="false"] > div:first-child {
    width: 280px;
    margin-left: -280px;
}

html, body, [class*="css"], .stApp {
    font-family: var(--font-body) !important;
    background-color: var(--bg-base) !important;
    color: var(--text-primary) !important;
}

#MainMenu, footer { visibility: hidden; }

header[data-testid="stHeader"] {
    background-color: var(--bg-base) !important;
}

.block-container {
    padding: 2rem 2.5rem 4rem !important;
    max-width: 1400px;
}

[data-testid="stSidebar"] {
    background-color: var(--bg-surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.5rem; }

[data-testid="stSidebar"] .stRadio label {
    font-size: 0.8rem !important;
    letter-spacing: 0.04em;
    color: var(--text-secondary) !important;
    padding: 0.4rem 0.6rem !important;
    border-radius: var(--radius-sm);
    transition: all 0.15s ease;
}
[data-testid="stSidebar"] .stRadio label:hover {
    color: var(--text-primary) !important;
    background: var(--bg-highlight) !important;
}

hr {
    border: none !important;
    border-top: 1px solid var(--border) !important;
    margin: 1.8rem 0 !important;
}

.page-header { margin-bottom: 2rem; }
.page-header h1 {
    font-size: 1.7rem; font-weight: 700;
    letter-spacing: -0.02em; color: var(--text-primary);
    margin: 0 0 0.25rem 0;
}
.page-header p {
    font-size: 0.82rem; color: var(--text-secondary);
    margin: 0; letter-spacing: 0.02em;
}

.stat-card {
    background: var(--bg-surface);
    border: 1px solid var(--border);
    border-top: 2px solid var(--accent-teal);
    border-radius: var(--radius-md);
    padding: 1.1rem 1.3rem;
    position: relative; overflow: hidden;
}
.stat-card::before {
    content: ''; position: absolute; inset: 0;
    background: linear-gradient(135deg, rgba(0,212,170,0.04) 0%, transparent 60%);
    pointer-events: none;
}
.stat-card-label {
    font-size: 0.7rem; font-weight: 600; letter-spacing: 0.1em;
    text-transform: uppercase; color: var(--text-secondary); margin-bottom: 0.5rem;
}
.stat-card-value {
    font-size: 1.8rem; font-weight: 800; color: var(--text-primary);
    font-variant-numeric: tabular-nums; line-height: 1; letter-spacing: -0.03em;
}
.stat-card-sub {
    font-size: 0.72rem; color: var(--text-muted);
    margin-top: 0.3rem; font-family: var(--font-mono);
}

.pillar-card {
    background: var(--bg-surface); border: 1px solid var(--border);
    border-radius: var(--radius-lg); padding: 1.6rem; height: 100%;
}
.pillar-tag {
    display: inline-block; font-size: 0.65rem; font-weight: 700;
    letter-spacing: 0.12em; text-transform: uppercase;
    padding: 0.25rem 0.6rem; border-radius: 4px; margin-bottom: 0.9rem;
}
.tag-ppi { background: rgba(0,212,170,0.15);  color: var(--accent-teal); }
.tag-cfs { background: rgba(74,158,255,0.15); color: var(--accent-blue); }
.tag-ens { background: rgba(255,107,53,0.15); color: var(--accent-orange); }

.pillar-card h3 {
    font-size: 1rem; font-weight: 700;
    color: var(--text-primary); margin: 0 0 0.25rem 0;
}
.pillar-weight {
    font-size: 0.75rem; color: var(--text-secondary);
    font-family: var(--font-mono); margin-bottom: 0.9rem;
}
.pillar-card p, .pillar-card li {
    font-size: 0.82rem; color: var(--text-secondary); line-height: 1.6;
}
.pillar-card ul { padding-left: 1rem; }
.pillar-highlight {
    font-size: 0.78rem; background: var(--bg-highlight);
    border-left: 2px solid var(--accent-teal);
    padding: 0.5rem 0.8rem;
    border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
    color: var(--text-secondary); margin-top: 1rem;
    font-family: var(--font-mono);
}

.leader-banner {
    background: linear-gradient(90deg, rgba(0,212,170,0.08) 0%, transparent 80%);
    border: 1px solid rgba(0,212,170,0.25);
    border-left: 3px solid var(--accent-teal);
    border-radius: var(--radius-md);
    padding: 0.9rem 1.2rem;
    display: flex; align-items: center; flex-wrap: wrap; gap: 1rem; margin-bottom: 1.5rem;
}
.leader-banner-label {
    font-size: 0.65rem; font-weight: 700; letter-spacing: 0.12em;
    text-transform: uppercase; color: var(--accent-teal);
}
.leader-banner-name { font-size: 1.1rem; font-weight: 700; color: var(--text-primary); }
.leader-banner-score { font-family: var(--font-mono); font-size: 0.85rem; color: var(--text-secondary); }

.section-heading {
    font-size: 0.7rem; font-weight: 700; letter-spacing: 0.12em;
    text-transform: uppercase; color: var(--text-muted);
    margin-bottom: 1rem; padding-bottom: 0.5rem;
    border-bottom: 1px solid var(--border);
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
}

[data-testid="stMetric"] {
    background: var(--bg-surface); border: 1px solid var(--border);
    border-radius: var(--radius-md); padding: 1rem 0.75rem !important;
}
[data-testid="stMetric"] label {
    font-size: 0.68rem !important; font-weight: 600 !important;
    letter-spacing: 0.1em !important; text-transform: uppercase !important;
    color: var(--text-muted) !important;
}
[data-testid="stMetric"] [data-testid="stMetricValue"] {
    font-size: 1.6rem !important; font-weight: 800 !important;
    color: var(--text-primary) !important; letter-spacing: -0.02em !important;
}

[data-testid="stSlider"] label {
    font-size: 0.72rem !important; font-weight: 600 !important;
    letter-spacing: 0.06em !important; color: var(--text-secondary) !important;
}
[data-testid="stSelectbox"] label {
    font-size: 0.72rem !important; font-weight: 600 !important;
    letter-spacing: 0.06em !important; color: var(--text-secondary) !important;
}

[data-baseweb="tab-list"] {
    background: transparent !important; gap: 0.5rem !important;
    border-bottom: 1px solid var(--border) !important;
}
[data-baseweb="tab"] {
    font-size: 0.78rem !important; font-weight: 600 !important;
    letter-spacing: 0.05em !important; color: var(--text-secondary) !important;
    background: transparent !important; border: none !important;
    padding: 0.6rem 1rem !important;
}
[aria-selected="true"][data-baseweb="tab"] {
    color: var(--accent-teal) !important;
    border-bottom: 2px solid var(--accent-teal) !important;
}

.stAlert { background: var(--bg-surface) !important; border-radius: var(--radius-md) !important; font-size: 0.82rem !important; }
.stCaption, [data-testid="caption"] { color: var(--text-muted) !important; font-size: 0.72rem !important; }

.home-hero { padding: 2rem 0 1.5rem; border-bottom: 1px solid var(--border); margin-bottom: 1.2rem; }
.home-hero-eyebrow {
    font-size: 0.7rem; font-weight: 700; letter-spacing: 0.15em;
    text-transform: uppercase; color: var(--accent-teal); margin-bottom: 1rem;
}
.home-hero h1 {
    font-size: clamp(2rem, 4vw, 3.2rem); font-weight: 900;
    letter-spacing: -0.04em; line-height: 1.05;
    color: var(--text-primary); margin: 0 0 1rem 0;
}
.home-hero h1 span { color: var(--accent-teal); -webkit-text-stroke: 0; }
.home-hero-sub {
    font-size: 0.95rem; color: var(--text-secondary);
    max-width: 580px; line-height: 1.65; margin: 0;
}

.validation-strip {
    display: flex; gap: 2rem; padding: 1.2rem 0;
    border-top: 1px solid var(--border);
    border-bottom: 1px solid var(--border);
    margin: 2rem 0; flex-wrap: wrap;
}
.val-item-label { font-size: 0.65rem; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; color: var(--text-muted); margin-bottom: 0.2rem; }
.val-item-value { font-size: 1rem; font-weight: 700; color: var(--text-primary); font-family: var(--font-mono); }
.val-item-desc  { font-size: 0.72rem; color: var(--text-secondary); }

.score-ring-wrap {
    display: flex; flex-direction: column; align-items: center; gap: 0.3rem;
    padding: 1.5rem; background: var(--bg-surface);
    border: 1px solid var(--border); border-radius: var(--radius-lg);
}
.score-ring-label { font-size: 0.65rem; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; color: var(--text-muted); }
.score-ring-value { font-size: 3rem; font-weight: 900; color: var(--accent-teal); letter-spacing: -0.05em; line-height: 1; }
.score-ring-rank  { font-size: 0.82rem; color: var(--text-secondary); font-family: var(--font-mono); }

.vs-player-block {
    text-align: center; padding: 1.5rem;
    background: var(--bg-surface); border: 1px solid var(--border); border-radius: var(--radius-lg);
}
.vs-player-name  { font-size: 1.3rem; font-weight: 800; color: var(--text-primary); letter-spacing: -0.02em; }
.vs-player-rank  { font-size: 0.78rem; color: var(--text-secondary); font-family: var(--font-mono); margin-top: 0.3rem; }
.vs-player-score { font-size: 2rem; font-weight: 900; margin-top: 0.5rem; letter-spacing: -0.04em; }
.vs-divider { display: flex; align-items: center; justify-content: center; font-size: 0.85rem; font-weight: 800; color: var(--text-muted); letter-spacing: 0.1em; }

.rising-info-box {
    background: var(--bg-surface); border: 1px solid var(--border);
    border-left: 3px solid var(--accent-orange); border-radius: var(--radius-md);
    padding: 1.1rem 1.4rem; font-size: 0.82rem; color: var(--text-secondary);
    line-height: 1.65; margin-bottom: 1.5rem;
}
.rising-info-box strong { color: var(--accent-orange); }

.app-footer {
    margin-top: 4rem; padding-top: 1.5rem;
    border-top: 1px solid var(--border);
    font-size: 0.7rem; color: var(--text-muted); letter-spacing: 0.04em;
}
[data-testid="stSidebar"] .stRadio label p,
[data-testid="stMetricValue"] { color: var(--text-primary) !important; }
[data-testid="stCaptionContainer"] p, [data-testid="stCaptionContainer"] { color: var(--text-muted) !important; opacity: 1; }
.era-grid {
    display: grid; gap: 1rem; margin-top: 0.5rem;
    grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
}
@media (max-width: 760px) {
    .block-container { padding-inline: 1rem; }
    .leader-banner { display: grid; grid-template-columns: 1fr 1fr; }
    .leader-banner > :first-child { grid-column: 1 / -1; }
    .leader-banner > :nth-child(2) { display: none; }
    .validation-strip { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
    .era-grid { grid-template-columns: 1fr 1fr; gap: 0.5rem; }
    .stat-card { padding: 0.8rem; }
}
</style>
""", unsafe_allow_html=True)


# ─── PLOTLY THEME ─────────────────────────────────────────────────────────────
# Base layout WITHOUT xaxis/yaxis/legend — pass those per-chart to avoid duplicate-kwarg errors
_AXIS = dict(gridcolor="#1E2A3E", linecolor="#1E2A3E", tickcolor="#1E2A3E", zerolinecolor="#1E2A3E")

PLOTLY_BASE = dict(
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#8892A4", size=11),
    margin=dict(l=20, r=20, t=40, b=40),
)

def plotly_layout(**overrides):
    """Merge base layout with per-chart axis/legend overrides safely."""
    layout = dict(
        **PLOTLY_BASE,
        xaxis=_AXIS.copy(),
        yaxis=_AXIS.copy(),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#1E2A3E", borderwidth=1),
    )
    # Deep-merge xaxis/yaxis so callers can extend them
    for key in ("xaxis", "yaxis"):
        if key in overrides:
            merged = {**layout[key], **overrides.pop(key)}
            layout[key] = merged
    layout.update(overrides)
    return layout

COLORS = dict(teal="#00D4AA", orange="#FF6B35", blue="#4A9EFF", red="#FF4757")


# The validated export is shared across all pages. No older-table fallback.
try:
    master_df, sim_df, timeline, all_eras, meta = snapshot()
except (OSError, ValueError, KeyError):
    st.error("Dashboard snapshot missing or inconsistent. Run python scripts/prepare_dashboard.py.")
    st.stop()
players = master_df.set_index("batter_id",drop=False)
player_ids = dict(zip(master_df.batter, master_df.batter_id))
player_list = list(player_ids)
count = len(master_df)
period = f"{meta['start']} to {meta['end']}"
leader_row = master_df.iloc[0]
dominant = master_df.loc[master_df.c3_score.idxmax()]
era_leader = master_df.loc[master_df.era_adj_avg.idxmax()]


# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding: 0.5rem 0 1.5rem;">
        <div style="display:flex; align-items:center; gap:0.6rem; margin-bottom:0.3rem;">
            <span style="font-size:1.8rem;">🏏</span>
            <span style="font-size:1.5rem; font-weight:800; letter-spacing:-0.02em; color:#F0F4FF;">CricMetric</span>
            <span style="font-size:0.75rem; font-weight:700; letter-spacing:0.1em; color:#00D4AA;
                         background:rgba(0,212,170,0.12); padding:2px 6px; border-radius:4px;">AI</span>
        </div>
        <div style="font-size:0.72rem; color:#94A3B8; letter-spacing:0.04em;">
            Context-Aware ODI Batter Rankings
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-heading">Navigation</div>', unsafe_allow_html=True)

    page = st.radio(
        "nav",
        ["🏠  Overview", "🏆  Rankings", "🔍  Player Profile",
         "⚔️  Head to Head", "⭐  Player Similarity", "📊  Era Explorer","🤖  AI Assistant"],
        label_visibility="collapsed"
    )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Dataset</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div style="display:grid; grid-template-columns:1fr 1fr; gap:0.8rem;">
        <div><div style="font-size:1rem;font-weight:800;color:#F0F4FF;">{count}</div><div style="font-size:0.65rem;color:#94A3B8;">Batters</div></div>
        <div><div style="font-size:1rem;font-weight:800;color:#F0F4FF;">{meta['matches']:,}</div><div style="font-size:0.65rem;color:#94A3B8;">Matches</div></div>
        <div><div style="font-size:1rem;font-weight:800;color:#F0F4FF;">{meta['events']:,}</div><div style="font-size:0.65rem;color:#94A3B8;">Deliveries</div></div>
        <div><div style="font-size:1rem;font-weight:800;color:#F0F4FF;">{meta['start'][:4]}–{meta['end'][2:4]}</div><div style="font-size:0.65rem;color:#94A3B8;">Coverage</div></div>
    </div>
    """, unsafe_allow_html=True)
    st.caption(f"{period} · Incomplete coverage, including no Afghanistan matches. Figures cover recorded ODIs only.")


# ─── PAGE: OVERVIEW ───────────────────────────────────────────────────────────
if page == "🏠  Overview":

    st.markdown(f"""
    <div class="home-hero">
        <div class="home-hero-eyebrow">ODI Batting Intelligence Platform</div>
        <h1>ODI batting rankings<br><span>in context</span></h1>
        <p class="home-hero-sub">
            CricMetric AI compares {count} qualified batters across {meta['matches']:,} recorded ODIs
            using pressure performance, individual contributions and era-adjusted batting quality.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="validation-strip">
        <div><div class="val-item-label">Score vs ICC rating</div><div class="val-item-value">r = {meta['pearson']:.3f}</div><div class="val-item-desc">{meta['targets']} January rating targets</div></div>
        <div><div class="val-item-label">Win Prob Model</div><div class="val-item-value">AUC {meta['auc']:.3f}</div><div class="val-item-desc">Innings logistic · 2022–25</div></div>
        <div><div class="val-item-label">Ridge R²</div><div class="val-item-value">{meta['ridge']['r2']:.3f}</div><div class="val-item-desc">ICC rating · 5 player folds</div></div>
        <div><div class="val-item-label">PPI / CFS / ENS</div><div class="val-item-value">35/35/30</div><div class="val-item-desc">Score weights (%)</div></div>
        <div><div class="val-item-label">Qualification</div><div class="val-item-value">{meta['cutoff']}</div><div class="val-item-desc">Non-wide balls faced</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-heading">Three Pillars</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(f"""
        <div class="pillar-card">
            <div class="pillar-tag tag-ppi">PPI · 35%</div>
            <h3>Pressure Performance Index</h3>
            <p class="pillar-weight">Four situations with small-sample smoothing</p>
            <p>Measures performance during collapses, contested chases and World Cups.</p>
            <ul>
                <li><strong style="color:#F0F4FF">S1</strong> Setting a target, 3+ wickets down in the first 20 overs</li>
                <li><strong style="color:#F0F4FF">S2</strong> Contested chase, overs 31–50, 20–80% pre-ball win probability</li>
                <li><strong style="color:#F0F4FF">S3</strong> Men's ODI World Cup matches</li>
                <li><strong style="color:#F0F4FF">S4</strong> Winning chases, 3+ wickets down in the first 25 overs</li>
            </ul>
            <div class="pillar-highlight">{leader_row.batter} · S2 score {leader_row.s2_score:.2f} / 100</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="pillar-card">
            <div class="pillar-tag tag-cfs">CFS · 35%</div>
            <h3>Clutch Factor Score</h3>
            <p class="pillar-weight">Three measures of batting contribution</p>
            <p>Combines individual win probability changes with role-adjusted scoring contributions.</p>
            <ul>
                <li><strong style="color:#F0F4FF">C1</strong> Win probability added (WPA), total and smoothed per innings</li>
                <li><strong style="color:#F0F4FF">C2</strong> Top-scoring and team-adjusted win excess</li>
                <li><strong style="color:#F0F4FF">C3</strong> Dominance relative to batting opportunity</li>
            </ul>
            <div class="pillar-highlight">{dominant.batter} · C3 score {dominant.c3_score:.2f} / 100</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="pillar-card">
            <div class="pillar-tag tag-ens">ENS · 30%</div>
            <h3>Era Normalisation Score</h3>
            <p class="pillar-weight">Because 300 in 2003 ≠ 300 in 2023</p>
            <p>Adjusts the smoothed average for scoring conditions across the years each batter played.</p>
            <ul>
                <li><strong style="color:#F0F4FF">E1</strong> Smoothed average adjusted for yearly scoring rates</li>
                <li><strong style="color:#F0F4FF">E2</strong> Recorded runs on a logarithmic scale</li>
                <li><strong style="color:#F0F4FF">E3</strong> Opposition quality — era-adjusted bowling strength</li>
            </ul>
            <div class="pillar-highlight">{era_leader.batter} · Adjusted average {era_leader.era_adj_avg:.2f}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-heading">What the score captures</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown(f"""
        <div style="background:var(--bg-surface); border:1px solid var(--border);
                    border-radius:var(--radius-lg); padding:1.6rem; font-size:0.85rem;
                    color:var(--text-secondary); line-height:1.7;">
            An ODI average records runs per dismissal. The circumstances of an innings can vary
            with wickets lost, the chase equation and the scoring environment.
            <br><br>
            CricMetric combines ten components into three pillars. ICC ratings provide a separate
            comparison using each player's highest usable January rating in the available records.
            Ridge regression has a five-fold mean absolute error of {meta['ridge']['mae']:.2f} rating points.
            These retrospective features can include matches played after the rating date.
            <br><br>
            <span style="color:#F0F4FF; font-weight:600;">A score reflects the observed period.
            Incomplete careers and sparse opportunities limit comparisons.</span>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        fig = go.Figure(go.Bar(
            x=["Pressure", "Contribution", "Era"],
            y=[35, 35, 30],
            text=["PPI · 35%", "CFS · 35%", "ENS · 30%"],
            textposition="outside",
            marker_color=[COLORS["teal"], COLORS["blue"], COLORS["orange"]],
        ))
        fig.update_layout(
            **plotly_layout(
                height=280,
                title=dict(text="Composite score weights", font=dict(size=11), x=0),
                yaxis=dict(visible=False,range=[0,45]),
                showlegend=False,
            )
        )
        st.plotly_chart(fig, width="stretch")

    st.markdown("""
    <div class="app-footer">
        Built by Kadiyapu Durgesh Kumar · VIT-AP University 2028 ·
        <a href="https://github.com/Durgeshkadiyapu/CricMetric-AI"
           style="color:#00D4AA; text-decoration:none;">github.com/Durgeshkadiyapu/CricMetric-AI</a>
    </div>
    """, unsafe_allow_html=True)


# ─── PAGE: RANKINGS ───────────────────────────────────────────────────────────
elif page == "🏆  Rankings":

    st.markdown(f"""
    <div class="page-header">
        <h1>ODI Batter Rankings</h1>
        <p>35% PPI · 35% CFS · 30% ENS · {count} qualified batters · {period}</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-heading">Filters</div>', unsafe_allow_html=True)
    f1, f2, f3, f4 = st.columns(4)
    with f1: top_n   = st.slider("Show top N", 10, len(master_df), 100)
    with f2: min_ppi = st.slider("Min PPI", 0, 100, 0)
    with f3: min_cfs = st.slider("Min CFS", 0, 100, 0)
    with f4:
        sort_label = st.selectbox("Sort by", ["Final Score", "PPI", "CFS", "ENS"])
        sort_by = "FINAL_SCORE" if sort_label == "Final Score" else sort_label

    filtered = leaderboard(master_df, sort_by, top_n, min_ppi, min_cfs)
    if filtered.empty:
        st.info("No batter meets both thresholds. Lower Min PPI or Min CFS to see results.")
        st.stop()
    st.caption("Rank is the overall position. Filters keep that rank and include ties at the cutoff.")

    leader = filtered.iloc[0]
    st.markdown(f"""
    <div class="leader-banner">
        <div>
            <div class="leader-banner-label">👑 Leading by {sort_label}</div>
            <div class="leader-banner-name">{leader['batter']}</div>
        </div>
        <div style="border-left:1px solid #1E2A3E; height:36px;"></div>
        <div><div class="leader-banner-label">Final Score</div>
             <div class="leader-banner-score" style="color:#00D4AA;font-size:1.3rem;font-weight:800;">{leader['FINAL_SCORE']:.2f}</div></div>
        <div><div class="leader-banner-label">PPI</div><div class="leader-banner-score">{leader['PPI']:.2f}</div></div>
        <div><div class="leader-banner-label">CFS</div><div class="leader-banner-score">{leader['CFS']:.2f}</div></div>
        <div><div class="leader-banner-label">ENS</div><div class="leader-banner-score">{leader['ENS']:.2f}</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-heading">Rankings Table</div>', unsafe_allow_html=True)
    display = filtered[["Rank","batter","FINAL_SCORE","PPI","CFS","ENS","career_avg","career_runs"]].copy()
    display.columns = ["Rank","Batter","Final Score","PPI","CFS","ENS","Observed Avg","Recorded Runs"]
    display = display.round(2)
    st.dataframe(
        display, hide_index=True, width="stretch", height=600,
        column_config={
            "Final Score": st.column_config.ProgressColumn("Final Score", min_value=0, max_value=100, format="%.2f"),
            "PPI":         st.column_config.ProgressColumn("PPI",         min_value=0, max_value=100, format="%.2f"),
            "CFS":         st.column_config.ProgressColumn("CFS",         min_value=0, max_value=100, format="%.2f"),
            "ENS":         st.column_config.ProgressColumn("ENS",         min_value=0, max_value=100, format="%.2f"),
        }
    )

    st.markdown("<br>", unsafe_allow_html=True)
    top20 = top_with_ties(filtered, sort_by, 20)
    st.markdown(f'<div class="section-heading">Pillar scores by {sort_label} ({len(top20)} shown)</div>',
                unsafe_allow_html=True)
    fig = go.Figure()
    for label, col, color in [("PPI", "PPI", COLORS["teal"]), ("CFS", "CFS", COLORS["blue"]), ("ENS", "ENS", COLORS["orange"])]:
        fig.add_trace(go.Bar(name=label, x=top20["batter"], y=top20[col], marker_color=color))
    fig.update_layout(**plotly_layout(barmode="group", height=480, xaxis_tickangle=-40, legend=dict(orientation="h", y=1.08)))
    st.plotly_chart(fig, width="stretch")

    st.markdown(f'<div class="section-heading">Score Distribution — All {count} Batters</div>', unsafe_allow_html=True)
    fig2 = px.histogram(master_df, x="FINAL_SCORE", nbins=30, color_discrete_sequence=[COLORS["teal"]])
    fig2.update_traces(marker_line_color=COLORS["teal"], marker_line_width=0.5, opacity=0.85)
    fig2.update_layout(**plotly_layout(height=340, xaxis=dict(title="Final Score"), yaxis=dict(title="Batters")))
    st.plotly_chart(fig2, width="stretch")


# ─── PAGE: PLAYER PROFILE ─────────────────────────────────────────────────────
elif page == "🔍  Player Profile":

    st.markdown("""
    <div class="page-header">
        <h1>Player Profile</h1>
        <p>Pressure, contribution and era scores with observed batting statistics</p>
    </div>
    """, unsafe_allow_html=True)

    selected_player = st.selectbox("Select batter", player_list)

    if selected_player:
        player = players.loc[player_ids[selected_player]]
        st.markdown("<br>", unsafe_allow_html=True)

        ring_col, m1, m2, m3, m4 = st.columns([1.2, 1, 1, 1, 1])
        with ring_col:
            st.markdown(f"""
            <div class="score-ring-wrap">
                <div class="score-ring-label">Overall Score</div>
                <div class="score-ring-value">{player['FINAL_SCORE']:.2f}</div>
                <div class="score-ring-rank">Rank #{int(player['FINAL_RANK'])}</div>
            </div>
            """, unsafe_allow_html=True)
        with m1: st.metric("PPI",        f"{player['PPI']:.2f}")
        with m2: st.metric("CFS",        f"{player['CFS']:.2f}")
        with m3: st.metric("ENS",        f"{player['ENS']:.2f}")
        with m4: st.metric("Innings", int(player["innings"]))

        st.markdown("<br>", unsafe_allow_html=True)
        st.caption(ranking_reason(player, master_df))
        st.caption(evidence(player))
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="section-heading">Radar Profile</div>', unsafe_allow_html=True)
            cats = ["PPI", "CFS", "ENS"]
            vals = [player["PPI"], player["CFS"], player["ENS"]]
            fig_r = go.Figure()
            fig_r.add_trace(go.Scatterpolar(
                r=vals + [vals[0]], theta=cats + [cats[0]],
                fill="toself", fillcolor="rgba(0,212,170,0.12)",
                line=dict(color=COLORS["teal"], width=2), name=selected_player,
            ))
            fig_r.update_layout(
                **PLOTLY_BASE,
                polar=dict(
                    bgcolor="rgba(0,0,0,0)",
                    radialaxis=dict(visible=True, range=[0, 100], gridcolor="#1E2A3E", tickfont=dict(size=9)),
                    angularaxis=dict(gridcolor="#1E2A3E"),
                ),
                height=380, showlegend=False,
            )
            st.plotly_chart(fig_r, width="stretch")

        with col2:
            st.markdown('<div class="section-heading">Component scores (0-100)</div>', unsafe_allow_html=True)
            situations = {
                label + (" (pooled)" if key.startswith("s") and player[key[:2]+"_innings"] == 0 else ""): player[key]
                for key, label in COMPONENT_LABELS.items()
            }
            colors = [COLORS["teal"]] * 4 + [COLORS["blue"]] * 3 + [COLORS["orange"]] * 3
            fig_b = go.Figure(go.Bar(
                x=list(situations.values()), y=list(situations.keys()),
                orientation="h", marker_color=colors, marker_line_width=0,
            ))
            fig_b.update_layout(**plotly_layout(height=380, xaxis=dict(range=[0, 100]), yaxis=dict(autorange="reversed"), showlegend=False))
            st.plotly_chart(fig_b, width="stretch")

        st.markdown('<div class="section-heading">Recorded Batting Statistics</div>', unsafe_allow_html=True)
        cs1, cs2, cs3 = st.columns(3)
        cs1.metric("Recorded Runs",          f"{int(player['career_runs']):,}")
        cs2.metric("Observed Average",       f"{player['career_avg']:.2f}")
        cs3.metric("Era-Adjusted Average", f"{player['era_adj_avg']:.2f}")

        st.caption(f"Individual WPA {player.total_wpa:+.3f} across {int(player.wpa_innings)} credited innings"
                   f" · C1 is a normalized score · Opponent quality imputed for {player.imputed_run_share:.1%} of runs.")
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-heading">ICC Rating Estimate</div>', unsafe_allow_html=True)
        tree = st.checkbox("Show XGBoost Tree SHAP instead of Ridge", value=False)
        try:
            base, effects, pred = icc_effects(player, meta, tree)
            st.caption(("XGBoost · " if tree else "Ridge regression · ") +
                       icc_caption(player, meta, base, pred, tree))
            st.caption("Tree SHAP values relative to the model reference." if tree else
                       "Each bar equals the fitted slope times the difference from the rated sample mean. "
                       "These associations do not establish cause.")
            effect_df = pd.DataFrame({
                "Feature": effects.index.map(COMPONENT_LABELS),
                "Rating effect": effects.values,
            }).sort_values("Rating effect", key=abs)
            effect_colors = [COLORS["teal"] if x > 0 else COLORS["red"] for x in effect_df["Rating effect"]]
            fig_s = go.Figure(go.Bar(
                x=effect_df["Rating effect"], y=effect_df["Feature"],
                orientation="h", marker_color=effect_colors, marker_line_width=0,
            ))
            fig_s.update_layout(**plotly_layout(
                height=380,
                xaxis=dict(title="Contribution to predicted ICC rating (points)"),
                showlegend=False,
            ))
            st.plotly_chart(fig_s, width="stretch")
        except Exception as e:
            st.warning(f"ICC explanation unavailable: {e}")


# ─── PAGE: HEAD TO HEAD ───────────────────────────────────────────────────────
elif page == "⚔️  Head to Head":

    st.markdown("""
    <div class="page-header">
        <h1>Head to Head</h1>
        <p>Compare overall scores, pressure situations and batting records</p>
    </div>
    """, unsafe_allow_html=True)

    sel1, sel2 = st.columns(2)
    with sel1: player1 = st.selectbox("Batter A", player_list, index=0)
    with sel2: player2 = st.selectbox("Batter B", player_list, index=1)

    if player1 == player2:
        st.info("Choose two different batters for comparison.")
    elif player1 and player2:
        p1 = players.loc[player_ids[player1]]
        p2 = players.loc[player_ids[player2]]
        st.caption(score_gap(p1,p2))

        st.markdown("<br>", unsafe_allow_html=True)
        hc1, hc_mid, hc2 = st.columns([2, 0.8, 2])
        with hc1:
            st.markdown(f"""
            <div class="vs-player-block" style="border-top:2px solid #00D4AA;">
                <div class="vs-player-name">{player1}</div>
                <div class="vs-player-rank">Rank #{int(p1['FINAL_RANK'])}</div>
                <div class="vs-player-score" style="color:#00D4AA;">{p1['FINAL_SCORE']:.2f}</div>
            </div>""", unsafe_allow_html=True)
        with hc_mid:
            st.markdown('<div class="vs-divider" style="height:100%;padding-top:2rem;">VS</div>', unsafe_allow_html=True)
        with hc2:
            st.markdown(f"""
            <div class="vs-player-block" style="border-top:2px solid #4A9EFF;">
                <div class="vs-player-name">{player2}</div>
                <div class="vs-player-rank">Rank #{int(p2['FINAL_RANK'])}</div>
                <div class="vs-player-score" style="color:#4A9EFF;">{p2['FINAL_SCORE']:.2f}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-heading">Pillars and selected components</div>', unsafe_allow_html=True)

        categories = ["PPI","CFS","ENS","S1","S2","S3","S4","C1","C2","C3"]
        p1_vals = [p1["PPI"],p1["CFS"],p1["ENS"],p1["s1_score"],p1["s2_score"],p1["s3_score"],p1["s4_score"],p1["c1_score"],p1["c2_score"],p1["c3_score"]]
        p2_vals = [p2["PPI"],p2["CFS"],p2["ENS"],p2["s1_score"],p2["s2_score"],p2["s3_score"],p2["s4_score"],p2["c1_score"],p2["c2_score"],p2["c3_score"]]

        fig_r = go.Figure()
        for name, vals, color, fill in [
            (player1, p1_vals, COLORS["teal"], "rgba(0,212,170,0.12)"),
            (player2, p2_vals, COLORS["blue"], "rgba(74,158,255,0.10)"),
        ]:
            fig_r.add_trace(go.Scatterpolar(
                r=vals + [vals[0]], theta=categories + [categories[0]],
                fill="toself", fillcolor=fill,
                line=dict(color=color, width=2), name=name,
            ))
        fig_r.update_layout(
            **PLOTLY_BASE,
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(visible=True, range=[0,100], gridcolor="#1E2A3E", tickfont=dict(size=9)),
                angularaxis=dict(gridcolor="#1E2A3E"),
            ),
            height=480,
            legend=dict(orientation="h", y=1.1, bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_r, width="stretch")

        st.markdown('<div class="section-heading">Metric by Metric</div>', unsafe_allow_html=True)
        rows = []
        for col, label in COMPARISON_METRICS.items():
            v1, v2 = p1[col], p2[col]
            winner = player1 if v1 > v2 else player2 if v2 > v1 else "—"
            rows.append({"Metric": label, player1: round(v1,2), player2: round(v2,2), "Winner": winner})
        comp_df = pd.DataFrame(rows)

        def highlight_winner(row):
            styles = ["","","",""]
            if row["Winner"] == player1:
                styles[1] = "background-color:rgba(0,212,170,0.12);color:#00D4AA;font-weight:600"
            elif row["Winner"] == player2:
                styles[2] = "background-color:rgba(74,158,255,0.12);color:#4A9EFF;font-weight:600"
            return styles

        st.dataframe(comp_df.style.apply(highlight_winner, axis=1), width="stretch", hide_index=True)
        for player in (p1, p2):
            st.caption(f"{player.batter} · {evidence(player)} · Total WPA {player.total_wpa:+.3f}")

        p1_wins = sum(1 for col in COMPARISON_METRICS if p1[col] > p2[col])
        p2_wins = sum(1 for col in COMPARISON_METRICS if p2[col] > p1[col])
        st.markdown("<br>", unsafe_allow_html=True)
        w1, w2, w3 = st.columns(3)
        st.caption("Counts include overlapping metrics. Only weighted PPI, CFS and ENS determine the overall score.")
        w1.metric(f"{player1} wins", f"{p1_wins} metrics")
        w2.metric("Tied",            f"{len(COMPARISON_METRICS)-p1_wins-p2_wins} metrics")
        w3.metric(f"{player2} wins", f"{p2_wins} metrics")


# ─── PAGE: PLAYER SIMILARITY ──────────────────────────────────────────────────
elif page == "⭐  Player Similarity":

    st.markdown(f"""
    <div class="page-header">
        <h1>Player Similarity</h1>
        <p>Explore cosine similarity across ten scoring inputs for {count} qualified ODI batters</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="rising-info-box">
        <strong>Methodology</strong> · Cosine similarity compares four pressure scores, three contribution scores,
        era-adjusted average, run volume and opposition quality.
        Similar scores describe recorded performance profiles. Batting technique can differ.
    </div>
    """, unsafe_allow_html=True)

    # player selector
    
    selected = st.selectbox("Select a batter to find similar players", player_list)

    if selected:
        player_data = players.loc[player_ids[selected]]
        player_sim = sim_df[sim_df.batter_id.eq(player_data.batter_id)].sort_values("rank")

        st.markdown("<br>", unsafe_allow_html=True)

        # selected player header
        st.markdown(f"""
        <div class="leader-banner">
            <div>
                <div class="leader-banner-label">Selected Player</div>
                <div class="leader-banner-name">{selected}</div>
            </div>
            <div style="border-left:1px solid #1E2A3E; height:36px;"></div>
            <div><div class="leader-banner-label">Rank</div>
                 <div class="leader-banner-score">#{int(player_data['FINAL_RANK'])}</div></div>
            <div><div class="leader-banner-label">Final Score</div>
                 <div class="leader-banner-score" style="color:#00D4AA;font-size:1.3rem;font-weight:800;">{player_data['FINAL_SCORE']:.2f}</div></div>
            <div><div class="leader-banner-label">PPI</div>
                 <div class="leader-banner-score">{player_data['PPI']:.2f}</div></div>
            <div><div class="leader-banner-label">CFS</div>
                 <div class="leader-banner-score">{player_data['CFS']:.2f}</div></div>
            <div><div class="leader-banner-label">ENS</div>
                 <div class="leader-banner-score">{player_data['ENS']:.2f}</div></div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-heading">5 Most Similar Batters</div>', 
                    unsafe_allow_html=True)

        # similarity cards
        cols = st.columns(5)
        for idx, (_, row) in enumerate(player_sim.iterrows()):
            with cols[idx]:
                sim_pct = row['similarity'] * 100
                st.markdown(f"""
                <div class="stat-card" style="text-align:center;">
                    <div class="stat-card-label">#{idx+1} Match</div>
                    <div style="font-size:0.95rem;font-weight:700;
                                color:#F0F4FF;margin:0.5rem 0;">
                        {row['similar_batter']}
                    </div>
                    <div class="stat-card-value" style="color:#00D4AA;font-size:1.5rem;">
                        {sim_pct:.1f}%
                    </div>
                    <div class="stat-card-sub">cosine similarity</div>
                    <div style="margin-top:0.5rem;font-size:0.72rem;color:#94A3B8;">
                        Rank #{int(row['FINAL_RANK'])} · Score {row['FINAL_SCORE']:.2f}
                    </div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # radar comparison - selected vs top match
        top_match = player_sim.iloc[0]['similar_batter']
        top_match_data = players.loc[player_sim.iloc[0].similar_id]

        st.markdown(f'<div class="section-heading">Profile Comparison — {selected} vs {top_match}</div>',
                    unsafe_allow_html=True)

        categories = ["PPI","CFS","ENS","S1","S2","S3","S4","C1","C2","C3"]
        p1_vals = [player_data["PPI"], player_data["CFS"], player_data["ENS"],
                   player_data["s1_score"], player_data["s2_score"],
                   player_data["s3_score"], player_data["s4_score"],
                   player_data["c1_score"], player_data["c2_score"],
                   player_data["c3_score"]]
        p2_vals = [top_match_data["PPI"], top_match_data["CFS"], top_match_data["ENS"],
                   top_match_data["s1_score"], top_match_data["s2_score"],
                   top_match_data["s3_score"], top_match_data["s4_score"],
                   top_match_data["c1_score"], top_match_data["c2_score"],
                   top_match_data["c3_score"]]

        fig_r = go.Figure()
        for name, vals, color, fill in [
            (selected,   p1_vals, COLORS["teal"],   "rgba(0,212,170,0.12)"),
            (top_match,  p2_vals, COLORS["orange"],  "rgba(255,107,53,0.10)"),
        ]:
            fig_r.add_trace(go.Scatterpolar(
                r=vals + [vals[0]], theta=categories + [categories[0]],
                fill="toself", fillcolor=fill,
                line=dict(color=color, width=2), name=name,
            ))
        fig_r.update_layout(
            **PLOTLY_BASE,
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(visible=True, range=[0,100],
                               gridcolor="#1E2A3E", tickfont=dict(size=9)),
                angularaxis=dict(gridcolor="#1E2A3E"),
            ),
            height=480,
            legend=dict(orientation="h", y=1.1, bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_r, width="stretch")

        st.markdown("<br>", unsafe_allow_html=True)

        # Compare the five closest profiles on the full cosine scale.
        st.markdown('<div class="section-heading">Similarity Scores — Top 5 Matches</div>',
                    unsafe_allow_html=True)

        fig2 = go.Figure(go.Bar(
            x=player_sim['similarity'],
            y=player_sim['similar_batter'],
            orientation='h',
            marker_color=COLORS["teal"],
            marker_line_width=0,
            text=player_sim['similarity'].round(4),
            textposition='inside',
            textfont=dict(color="#080C16", size=12),
        ))
        fig2.update_layout(**plotly_layout(
            height=300, yaxis=dict(autorange="reversed"),
            xaxis=dict(range=[0, 1], title="Cosine similarity"),
        ))
        st.plotly_chart(fig2, width="stretch")

        st.markdown("<br>", unsafe_allow_html=True)

        # interesting global findings
        st.markdown('<div class="section-heading">Notable Similarity Findings</div>',
                    unsafe_allow_html=True)

        # Derive all three examples from this snapshot, counting each pair once.
        pairs = sim_df.sort_values("similarity",ascending=False,kind="stable").copy()
        pairs["pair"] = [tuple(sorted(pair)) for pair in zip(pairs.batter_id,pairs.similar_id)]
        pairs = pairs.drop_duplicates("pair")
        first = pairs.batter_id.map(players["first"])
        other = pairs.similar_id.map(players["first"])
        cross = (first.gt(pairs.similar_id.map(players["last"])) |
                 other.gt(pairs.batter_id.map(players["last"])))
        modern = first.ge("2016") & other.ge("2016")
        for column, (tag, title, subset) in zip(st.columns(3), [
                ("ppi","Closest Pair",pairs),
                ("cfs","Non-overlapping periods",pairs[cross]),
                ("ens","Modern Match",pairs[modern])]):
            with column:
                if subset.empty:
                    st.caption(f"No recorded pair for {title}.")
                    continue
                match = subset.iloc[0]
                st.markdown(f"""
                <div class="pillar-card">
                    <div class="pillar-tag tag-{tag}">{title}</div>
                    <h3>{match.batter} ↔ {match.similar_batter}</h3>
                    <p>Similarity {match.similarity:.4f} across the ten scoring inputs.
                    Overall ranks #{int(players.loc[match.batter_id,'FINAL_RANK'])} and #{int(match.FINAL_RANK)}.</p>
                </div>""", unsafe_allow_html=True)

# ─── PAGE: ERA EXPLORER ───────────────────────────────────────────────────────
elif page == "📊  Era Explorer":

    st.markdown("""
    <div class="page-header">
        <h1>Era Explorer</h1>
        <p>How ODI scoring environments changed from 2002 to 2026 — and how we account for it</p>
    </div>
    """, unsafe_allow_html=True)

    periods = {"All years (2002–2026)":(2002,2026), "2002–2008":(2002,2008),
               "2009–2015":(2009,2015), "2016–2026":(2016,2026)}
    era_choice = st.selectbox("Era", list(periods))
    start, end = periods[era_choice]
    era_data = all_eras[all_eras.Year.between(start,end)]
    hardest = era_data.loc[era_data.Era_difficulty.idxmax()]
    easiest = era_data.loc[era_data.Era_difficulty.idxmin()]
    st.caption("Rates use runs off the bat per six non-wide balls faced. The first and last dataset years are partial.")

    tab1, tab2, tab3 = st.tabs(["Scoring Trends", "Era Difficulty", "Active Batters"])

    with tab1:
        st.markdown(f'<div class="section-heading">Off-bat runs per six balls · {start}–{end}</div>', unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=era_data["Year"], y=era_data["Runs_per_ball"] * 6,
            mode="lines+markers", name="Runs per six balls",
            line=dict(color=COLORS["teal"], width=2.5),
            marker=dict(size=7, color=COLORS["teal"]),
            fill="tozeroy", fillcolor="rgba(0,212,170,0.06)",
        ))
        for x0, x1, label, col in [
            (2002, 2008, "2002–08",       "rgba(0,212,170,0.07)"),
            (2009, 2015, "2009–15", "rgba(74,158,255,0.06)"),
            (2016, 2026, "2016–26",        "rgba(255,107,53,0.05)"),
        ]:
            if x1 < start or x0 > end:
                continue
            fig.add_vrect(x0=x0-.5, x1=x1+.5, fillcolor=col,
                          annotation_text=label,
                          annotation_font=dict(size=9, color="#94A3B8"),
                          annotation_position="top left")
        fig.update_layout(**plotly_layout(
            height=440,
            xaxis=dict(title="Year"),
            yaxis=dict(title="Off-bat runs per six balls"),
            hovermode="x unified",
        ))
        st.plotly_chart(fig, width="stretch")

        st.markdown(f"""
        <div class="era-grid">
            <div class="stat-card"><div class="stat-card-label">Period rate</div><div class="stat-card-value">{6*era_data.runs.sum()/era_data.balls.sum():.2f}</div><div class="stat-card-sub">{start}–{end}</div></div>
            <div class="stat-card"><div class="stat-card-label">Peak scoring</div><div class="stat-card-value">{6*easiest.Runs_per_ball:.2f}</div><div class="stat-card-sub">{int(easiest.Year)}</div></div>
            <div class="stat-card"><div class="stat-card-label">Lowest scoring</div><div class="stat-card-value">{6*hardest.Runs_per_ball:.2f}</div><div class="stat-card-sub">{int(hardest.Year)}</div></div>
            <div class="stat-card"><div class="stat-card-label">Years observed</div><div class="stat-card-value">{len(era_data)}</div><div class="stat-card-sub">Within selected period</div></div>
        </div>
        """, unsafe_allow_html=True)

    with tab2:
        st.markdown('<div class="section-heading">Era Difficulty Factor — Above 1 means a lower scoring rate</div>', unsafe_allow_html=True)
        bar_colors = [COLORS["teal"] if x > 1 else COLORS["red"] for x in era_data["Era_difficulty"]]
        fig2 = go.Figure(go.Bar(
            x=era_data["Year"], y=era_data["Era_difficulty"],
            marker_color=bar_colors, marker_line_width=0,
            text=era_data["Era_difficulty"].round(3), textposition="outside",
            textfont=dict(color="#8892A4", size=9),
        ))
        fig2.add_hline(y=1.0, line_dash="dot", line_color="#94A3B8",
                       annotation_text="Mean yearly scoring rate", annotation_font=dict(size=9))
        fig2.update_layout(**plotly_layout(
            height=440,
            xaxis=dict(title="Year"),
            yaxis=dict(title="Difficulty Factor"),
        ))
        st.plotly_chart(fig2, width="stretch")

        d1, d2 = st.columns(2)
        with d1:
            st.markdown(f"""
            <div class="pillar-card">
                <div class="pillar-tag tag-ppi">Lowest scoring rate</div>
                <h3>{int(hardest.Year)} — Factor {hardest.Era_difficulty:.4f}</h3>
                <p>The lowest observed scoring rate in this selection. ENS compares it with the mean across all years.</p>
            </div>""", unsafe_allow_html=True)
        with d2:
            st.markdown(f"""
            <div class="pillar-card">
                <div class="pillar-tag tag-ens">Highest scoring rate</div>
                <h3>{int(easiest.Year)} — Factor {easiest.Era_difficulty:.4f}</h3>
                <p>The highest observed scoring rate in this selection. Each batter’s adjustment uses their exposure by year.</p>
            </div>""", unsafe_allow_html=True)

    with tab3:
        st.markdown('<div class="section-heading">Full-period ENS for batters active in the selected years</div>', unsafe_allow_html=True)
        era_top = active_in_era(master_df, timeline, start, end)
        st.dataframe(era_top[["batter","FINAL_RANK","FINAL_SCORE","ENS","era_adj_avg","career_runs"]].round(2),
                     column_config={"batter": "Batter", "FINAL_RANK": "Overall rank",
                                    "FINAL_SCORE": "Final score", "era_adj_avg": "Era-adjusted avg",
                                    "career_runs": "Recorded runs"},
                     width="stretch", hide_index=True)
        st.caption("Top 15 by ENS including ties. Batters must have a recorded batting innings in the selected years. Scores and runs cover their full observed period.")
# ─── PAGE: AI ASSISTANT ───────────────────────────────────────────────────────
elif page == "🤖  AI Assistant":

    st.markdown("""
    <div class="page-header">
        <h1>AI Assistant</h1>
        <p>Ask about recorded ODI batting, rankings, comparisons or scoring eras</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="rising-info-box">
        Ask about any of the {count} qualified batters. Use a full name for shared surnames.
        Statistics cover recorded matches from {period}, so career totals can differ.
    </div>
    """, unsafe_allow_html=True)

    def show_answer(text):
        # Escape list markers so Markdown preserves the numeric ranks in a tie.
        st.markdown(re.sub(r"^(\d+)\.(?= )", r"\1\\.", text, flags=re.MULTILINE))

    # example questions
    st.markdown('<div class="section-heading">Example Questions</div>', 
                unsafe_allow_html=True)
    
    example_cols = st.columns(3)
    examples = [
        "Why does Kohli rank above Tendulkar?",
        "Who are the top 5 contested chase specialists?",
        "Compare MS Dhoni and AB de Villiers",
        "Who plays most like Virat Kohli?",
        "Was 2003 a harder scoring era than 2015?",
        "Explain Tendulkar's dominance score"
    ]
    
    for i, ex in enumerate(examples):
        with example_cols[i % 3]:
            if st.button(ex, key=f"ex_{i}"):
                st.session_state['prefill'] = ex

    st.divider()

    # initialize agent
    @st.cache_resource
    def get_agent(version):
        from agent import create_cricmetric_agent
        return create_cricmetric_agent()

    # chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                show_answer(msg["content"])
            else:
                st.write(msg["content"])

    # chat input
    prefill = st.session_state.pop('prefill', '')
    user_input = st.chat_input(
        "Ask about any ODI batter...",
    )
    
    if prefill and not user_input:
        user_input = prefill

    if user_input:
        # add user message
        st.session_state.messages.append({
            "role": "user", "content": user_input
        })
        with st.chat_message("user"):
            st.write(user_input)

        # get agent response
        with st.chat_message("assistant"):
            with st.spinner("Analyzing..."):
                try:
                    agent = get_agent(meta["hashes"]["players.parquet"])
                    response = agent.invoke({
                        "input": user_input,
                        "chat_history": [
                            (m["role"], m["content"]) 
                            for m in st.session_state.messages[-6:-1]
                        ]
                    })
                    answer = response['output']
                except Exception as e:
                    answer = "The assistant is unavailable. Check the local chat configuration or try again later."
                
                show_answer(answer)
                st.session_state.messages.append({
                    "role": "assistant", "content": answer
                })

    st.markdown("""
    <div class="app-footer">
        CricMetric-AI Agent · LangChain · Optional Groq routing · 8 tools · Player retrieval
    </div>
    """, unsafe_allow_html=True)
