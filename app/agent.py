import os
import pandas as pd
import numpy as np
import pickle
import json
from dotenv import load_dotenv
import sys
import os
sys.path.append(os.path.dirname(__file__))
from config import DATA_PATH
from langchain_groq import ChatGroq
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from huggingface_hub import hf_hub_download
load_dotenv()


HF_TOKEN = os.getenv("HF_TOKEN")

master_df = pd.read_csv(
    os.path.join(DATA_PATH, "master_player_features.csv")
)

similarity_df = pd.read_csv(
    os.path.join(DATA_PATH, "player_similarity.csv")
)

ens_df = pd.read_csv(
    os.path.join(DATA_PATH, "ens_scores.csv")
)

model_path = hf_hub_download(

    repo_id="durgeshkadiyapu123/cricmetric-assets",

    filename="xgb_ranking_model.pkl",

    repo_type="dataset"

)
timeline_path = hf_hub_download(

    repo_id="durgeshkadiyapu123/cricmetric-assets",

    filename="player_timeline.csv",

    repo_type="dataset"

)

timeline_df = pd.read_csv(timeline_path)

with open(model_path, "rb") as f:
    xgb_model = pickle.load(f)

import shap

shap_explainer = shap.TreeExplainer(xgb_model)

print("Data and models loaded successfully")


# ─── NAME RESOLUTION HELPER ───────────────────────────────────────────────────
def find_player(df: pd.DataFrame, player_name: str, name_col: str = "batter") -> pd.DataFrame:
    """Resolve a user-typed name (e.g. 'Virat Kohli') against stored
    'Initial Surname' format (e.g. 'V Kohli').

    Tries, in order:
      1. Exact case-insensitive match
      2. Surname-only match (last word of the typed name)
      3. Fallback: original substring-contains behavior
    """
    name = player_name.strip()
    if not name:
        return df.iloc[0:0]  # empty frame, same columns

    # 1. exact match
    exact = df[df[name_col].str.lower() == name.lower()]
    if len(exact) > 0:
        return exact

    # 2. surname match — last word of the typed name
    surname = name.split()[-1]
    surname_match = df[df[name_col].str.contains(surname, case=False, na=False, regex=False)]
    if len(surname_match) > 0:
        return surname_match

    # 3. fallback to original substring behavior (typed name inside stored name)
    return df[df[name_col].str.contains(name, case=False, na=False, regex=False)]


# ─── TOOL 1: STATS FETCHER ────────────────────────────────────────────────────
@tool
def stats_fetcher(player_name: str) -> str:
    """Fetch complete stats for any ODI batter by name.
    Use this when user asks about a specific player's scores, rank, or metrics."""

    matches = find_player(master_df, player_name)

    if len(matches) == 0:
        return f"Player '{player_name}' not found in database."

    player = matches.iloc[0]

    result = {
        "name": player['batter'],
        "rank": int(player['FINAL_RANK']),
        "final_score": round(player['FINAL_SCORE'], 2),
        "PPI": round(player['PPI'], 2),
        "CFS": round(player['CFS'], 2),
        "ENS": round(player['ENS'], 2),
        "s1_early_collapse": round(player['s1_score'], 2),
        "s2_death_chase": round(player['s2_score'], 2),
        "s3_world_cup": round(player['s3_score'], 2),
        "s4_chase_recovery": round(player['s4_score'], 2),
        "c1_wpa": round(player['c1_score'], 2),
        "c2_match_winning": round(player['c2_score'], 2),
        "c3_dominance": round(player['c3_score'], 2),
        "career_avg": round(player['career_avg'], 2),
        "era_adj_avg": round(player['era_adj_avg'], 2),
        "career_runs": int(player['career_runs'])
    }

    return json.dumps(result, indent=2)


# ─── TOOL 2: RANKING TOOL ─────────────────────────────────────────────────────
@tool
def ranking_tool(metric: str, top_n: int = 10) -> str:
    """Get top N batters ranked by a specific metric.
    Metrics: FINAL_SCORE, PPI, CFS, ENS, s1_score, s2_score,
    s3_score, s4_score, c1_score, c2_score, c3_score
    Use this when user asks who is best at a specific skill."""

    valid_metrics = ['FINAL_SCORE', 'PPI', 'CFS', 'ENS',
                     's1_score', 's2_score', 's3_score', 's4_score',
                     'c1_score', 'c2_score', 'c3_score']

    if metric not in valid_metrics:
        return f"Invalid metric. Choose from: {valid_metrics}"

    top = master_df.sort_values(metric, ascending=False).head(top_n)

    result = []
    for i, (_, row) in enumerate(top.iterrows()):
        result.append(f"{i+1}. {row['batter']} — {metric}: {round(row[metric], 2)}")

    return f"Top {top_n} by {metric}:\n" + "\n".join(result)


# ─── TOOL 3: SHAP EXPLAINER ───────────────────────────────────────────────────
@tool
def shap_explainer_tool(player_name: str) -> str:
    """Explain WHY a player ranks where they do using SHAP values.
    Use this when user asks 'why does X rank here' or 'what drives X's ranking'."""

    feature_cols = [
        's1_score', 's2_score', 's3_score', 's4_score',
        'c1_score', 'c2_score', 'c3_score',
        'era_adj_avg_norm', 'volume_norm', 'opp_quality_norm'
    ]

    matches = find_player(master_df, player_name)

    if len(matches) == 0:
        return f"Player '{player_name}' not found."

    player = matches.iloc[0]
    player_features = matches[feature_cols].iloc[[0]]

    shap_vals = shap_explainer.shap_values(player_features)

    shap_df = pd.DataFrame({
        'feature': feature_cols,
        'shap_impact': shap_vals[0],
        'feature_value': player_features.values[0]
    }).sort_values('shap_impact', key=abs, ascending=False)

    result = [f"SHAP Explanation for {player['batter']} (Rank #{int(player['FINAL_RANK'])}, Score: {player['FINAL_SCORE']:.2f}):"]
    result.append("\nKey ranking drivers (positive = pushes rank up):")

    for _, row in shap_df.iterrows():
        direction = "↑" if row['shap_impact'] > 0 else "↓"
        result.append(
            f"  {direction} {row['feature']}: {row['shap_impact']:+.3f} "
            f"(value: {row['feature_value']:.2f})"
        )

    return "\n".join(result)


# ─── TOOL 4: HEAD TO HEAD ─────────────────────────────────────────────────────
@tool
def head_to_head_tool(player1: str, player2: str) -> str:
    """Compare two ODI batters across all metrics.
    Use this when user asks to compare two players."""

    p1_matches = find_player(master_df, player1)
    p2_matches = find_player(master_df, player2)

    if len(p1_matches) == 0:
        return f"Player '{player1}' not found."
    if len(p2_matches) == 0:
        return f"Player '{player2}' not found."

    p1 = p1_matches.iloc[0]
    p2 = p2_matches.iloc[0]

    metrics = ['FINAL_SCORE', 'PPI', 'CFS', 'ENS',
               's1_score', 's2_score', 's3_score', 's4_score',
               'c1_score', 'c2_score', 'c3_score',
               'career_avg', 'era_adj_avg']

    result = [f"Head to Head: {p1['batter']} (#{int(p1['FINAL_RANK'])}) vs {p2['batter']} (#{int(p2['FINAL_RANK'])})"]
    result.append("-" * 60)

    p1_wins = 0
    p2_wins = 0

    for metric in metrics:
        v1 = round(p1[metric], 2)
        v2 = round(p2[metric], 2)
        winner = "←" if v1 > v2 else "→" if v2 > v1 else "="
        if v1 > v2: p1_wins += 1
        elif v2 > v1: p2_wins += 1
        result.append(f"  {metric:20s}: {v1:6.2f} {winner} {v2:6.2f}")

    result.append("-" * 60)
    result.append(f"  {p1['batter']} wins: {p1_wins} metrics")
    result.append(f"  {p2['batter']} wins: {p2_wins} metrics")

    return "\n".join(result)


# ─── TOOL 5: SIMILARITY TOOL ──────────────────────────────────────────────────
@tool
def similarity_tool(player_name: str) -> str:
    """Find the most similar ODI batters to a given player.
    Use this when user asks who plays like X or who is similar to X."""

    matches = find_player(similarity_df, player_name)

    if len(matches) == 0:
        return f"Player '{player_name}' not found in similarity database."

    result = [f"Most similar batters to {matches.iloc[0]['batter']}:"]

    for _, row in matches.iterrows():
        result.append(
            f"  #{int(row['rank'])}. {row['similar_batter']} "
            f"(similarity: {row['similarity']:.4f}, rank: #{int(row['FINAL_RANK'])})"
        )

    return "\n".join(result)


# ─── TOOL 6: ERA COMPARATOR ───────────────────────────────────────────────────
@tool
def era_comparator(year: int) -> str:
    """Get era context for a specific year — how hard was it to score?
    Use this when user asks about a specific era or year in cricket history."""

    era_data = {
        2002: (0.8056, 1.0097), 2003: (0.7059, 1.1523),
        2004: (0.7422, 1.0959), 2005: (0.7751, 1.0494),
        2006: (0.7411, 1.0976), 2007: (0.7819, 1.0403),
        2008: (0.7791, 1.0440), 2009: (0.8148, 0.9983),
        2010: (0.8079, 1.0068), 2011: (0.7898, 1.0299),
        2012: (0.7984, 1.0188), 2013: (0.8051, 1.0103),
        2014: (0.8421, 0.9659), 2015: (0.8898, 0.9141),
        2016: (0.8763, 0.9282), 2017: (0.8702, 0.9347),
        2018: (0.8390, 0.9695), 2019: (0.8708, 0.9341),
        2020: (0.8666, 0.9386), 2021: (0.7843, 1.0371),
        2022: (0.7920, 1.0270), 2023: (0.8772, 0.9273),
        2024: (0.7983, 1.0189), 2025: (0.8547, 0.9517),
        2026: (0.8269, 0.9837)
    }

    if year not in era_data:
        return f"Year {year} not in dataset (2002-2026 only)."

    rpb, difficulty = era_data[year]
    rpo = round(rpb * 6, 3)

    if difficulty > 1.05:
        assessment = "HARDER than average — batters from this year get an upward adjustment in ENS"
    elif difficulty < 0.95:
        assessment = "EASIER than average — batters from this year get a slight downward adjustment in ENS"
    else:
        assessment = "AVERAGE difficulty — minimal ENS adjustment"

    return (
        f"Era Analysis for {year}:\n"
        f"  Runs per over: {rpo}\n"
        f"  Era difficulty factor: {difficulty}\n"
        f"  Assessment: {assessment}\n"
        f"  Context: League average RPO is 4.88 (factor = 1.0)"
    )

@tool
def player_timeline(player_name:str):
     """
Fetch a player's ODI career timeline.

Best used for queries regarding:
• ODI debut
• First ODI match
• Last ODI match
• Latest ODI appearance
• Career duration
• Years active
• Total ODI appearances

Returns structured information including:
- Total ODIs played
- Career span
- First ODI details
- Last ODI details
"""
     df = timeline_df[

        timeline_df['batter']

        .str.lower()

        ==

        player_name.lower()

    ]

     if len(df)==0:

        return "Player not found"

     df=df.sort_values(

        'match_date'

    )

     first=df.iloc[0]

     last=df.iloc[-1]

     matches=df['match_id'].nunique()

     first_date=pd.to_datetime(

        first['match_date']

    )

     last_date=pd.to_datetime(

        last['match_date']

    )

     years=round(

        (

        last_date-first_date

        ).days

        /365.25

        ,

        1

    )

     if first['team1']==first['batting_team']:

        first_opp=first['team2']

     else:

        first_opp=first['team1']

     if last['team1']==last['batting_team']:

        last_opp=last['team2']

     else:

        last_opp=last['team1']

     return f"""

Player:

{player_name}

ODIs Played:

{matches}

Career Span:

{years} years

Years Active:

{first_date.year}

-

{last_date.year}

First ODI:

Date:

{first['match_date']}

Opponent:

{first_opp}

Venue:

{first['venue']}

City:

{first['city']}


Last ODI:

Date:

{last['match_date']}

Opponent:

{last_opp}

Venue:

{last['venue']}

City:

{last['city']}

"""
# ─── RAG SETUP ────────────────────────────────────────────────────────────────
def build_rag_collections():

    embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
    player_docs = []

    for _, row in master_df.iterrows():

        doc = f"""
        Player: {row['batter']} Overall Rank: #{int(row['FINAL_RANK'])}
        Score: {row['FINAL_SCORE']:.2f}
        PPI: {row['PPI']:.2f}
        CFS: {row['CFS']:.2f}
        ENS: {row['ENS']:.2f}
        Career Runs: {int(row['career_runs'])}
        Career Average: {row['career_avg']:.2f}
        Era Adjusted Average: {row['era_adj_avg']:.2f}
        Early Collapse Score: {row['s1_score']:.2f}
        Death Chase Score: {row['s2_score']:.2f}
        World Cup Score: {row['s3_score']:.2f}
        Chase Recovery Score: {row['s4_score']:.2f}
        Win Probability Added:{row['c1_score']:.2f}
        Match Winning Ratio: {row['c2_score']:.2f}
        Dominance Score: {row['c3_score']:.2f}

        """.strip()
        player_docs.append(doc)

    player_vectorstore = Chroma.from_texts(

        texts=player_docs,

        embedding=embeddings,

        collection_name="player_cards"

    )

    print(

        f"Built player collection with {len(player_docs)} players"

    )

    return player_vectorstore, embeddings


# ─── TOOL 7: RAG SEARCH ───────────────────────────────────────────────────────
def create_rag_tool(vectorstore):
    @tool
    def player_knowledge_search(query: str) -> str:
        """Search the CricMetric-AI knowledge base for player analysis.
        Use this for detailed questions about specific players, comparisons,
        or when you need rich context about a player's performance profile."""

        docs = vectorstore.similarity_search(query, k=3)
        results = [doc.page_content for doc in docs]
        return "\n\n---\n\n".join(results)

    return player_knowledge_search


# ─── AGENT SETUP ──────────────────────────────────────────────────────────────
def create_cricmetric_agent():
    # build (or load) RAG
    vectorstore, embeddings = build_rag_collections()
    rag_tool = create_rag_tool(vectorstore)

    # all tools
    tools = [
        stats_fetcher,
        ranking_tool,
        shap_explainer_tool,
        head_to_head_tool,
        similarity_tool,
        era_comparator,
        player_timeline,
        rag_tool
    ]

    # LLM
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.1,
        api_key=os.getenv("GROQ_API_KEY"),
        streaming=True
    )

    # system prompt
    system_prompt = """You are CricMetric-AI Assistant, an expert ODI cricket analyst
powered by a sophisticated machine learning ranking system.

You have access to:
- Complete stats for 475 qualified ODI batters (2002-2026)
- Context-aware rankings using PPI, CFS, and ENS metrics
- SHAP explanations for every ranking decision
- Player similarity network
- Era difficulty analysis

Key facts about the system:
- PPI (35%): Pressure Performance across 4 situations (early collapse, death chase, World Cup, chase recovery)
- CFS (35%): Clutch Factor using Win Probability Added, match-winning ratio, dominance score
- ENS (30%): Era-Normalised quality using era-adjusted average, career volume, opposition quality
- All metrics use Bayesian shrinkage — no arbitrary cutoffs
- Validated against ICC ratings: Pearson r=0.74, XGBoost R²=0.59
- Win Probability Model: Random Forest AUC=0.85, trained on 1.3M balls

Note on player names: the underlying data stores names in "Initial Surname"
format (e.g. "V Kohli", "SR Tendulkar"). If a tool call for a full name fails,
retry once using just the surname before giving up.

Always:
- Use tools to get accurate data before answering
- Cite specific numbers from the tools
- Explain the cricket reasoning behind rankings
- Be conversational but precise
Also note that the data is from 2002-2026, so any player outside that range may not be found.
Current #1 ranked ODI batter: V Kohli (score: 80.28)
"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_tool_calling_agent(llm, tools, prompt)

    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=5,
        handle_parsing_errors=True
    )

    return agent_executor


if __name__ == "__main__":
    print("Building CricMetric-AI agent...")
    agent = create_cricmetric_agent()
    print("Agent ready!")

    # test
    response = agent.invoke({
        "input": "Which is last match of odi played by virat kohli?",
        "chat_history": []
    })
    print(response['output'])