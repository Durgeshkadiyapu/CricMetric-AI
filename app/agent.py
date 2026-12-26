import os
import pandas as pd
import re
import json
from dotenv import load_dotenv
import sys
sys.path.append(os.path.dirname(__file__))
from identities import Players, key
from config import top_with_ties, icc_effects, icc_caption, ranking_reason, score_gap, snapshot
from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from functools import lru_cache
load_dotenv()


master_df, similarity_df, timeline_df, eras, meta = snapshot()

registry = Players(master_df)
records = master_df.set_index("batter_id",drop=False)
scope = (f"Recorded ODIs only ({meta['start']} to {meta['end']}). "
         "Coverage is incomplete. Batting appearances can exclude matches without batting.")

# ─── TOOL 1: STATS FETCHER ────────────────────────────────────────────────────
@tool
def stats_fetcher(player_name: str) -> str:
    """Fetch complete stats for any ODI batter by name.
    Use this when user asks about a specific player's scores, rank, or metrics."""

    pid, error = registry.lookup(player_name)
    if error:
        return error
    player = records.loc[pid]

    result = {
        "scope": scope,
        "batter_id": pid,
        "balls_faced": int(player.balls),
        "dismissals": int(player.dismissals),
        "strike_rate": round(100*player.career_runs/player.balls,2),
        "matches_batted": int(timeline_df.loc[timeline_df.batter_id.eq(pid),"match_id"].nunique()),
        "name": player['batter'],
        "rank": int(player['FINAL_RANK']),
        "ranking_reason": ranking_reason(player,master_df),
        "final_score": round(player['FINAL_SCORE'], 2),
        "PPI": round(player['PPI'], 2),
        "CFS": round(player['CFS'], 2),
        "ENS": round(player['ENS'], 2),
        "s1_early_collapse": round(player['s1_score'], 2),
        "s2_contested_chase": round(player['s2_score'], 2),
        "s3_world_cup": round(player['s3_score'], 2),
        "s4_chase_recovery": round(player['s4_score'], 2),
        "c1_wpa_score": round(player['c1_score'], 2),
        "total_wpa": float(player.total_wpa),
        "innings": int(player.innings),
        "pressure_innings": [int(player[f"s{i}_innings"]) for i in range(1,5)],
        "c2_top_score": round(player['c2_score'], 2),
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

    metric = next((m for m in valid_metrics if m.lower()==metric.strip().lower()),None)
    if not 1 <= top_n <= len(records):
        return f"Choose a count from 1 to {len(records)}."
    if metric not in valid_metrics:
        return f"Invalid metric. Choose from: {valid_metrics}"

    top = top_with_ties(master_df,metric,top_n)
    ranks = top[metric].rank(method="min",ascending=False)
    result = []
    for idx, row in top.iterrows():
        result.append(f"{int(ranks[idx])}. {row['batter']} — {metric}: {round(row[metric], 2)}")

    return f"Top {top_n} by {metric} (including ties):\n" + "\n".join(result)


# ─── TOOL 3: SHAP EXPLAINER ───────────────────────────────────────────────────
@tool
def shap_explainer_tool(player_name: str, tree: bool = True) -> str:
    """Explain the ICC rating fit. Use tree=True for XGBoost SHAP or False for Ridge."""
    pid, error = registry.lookup(player_name)
    if error:
        return error
    player = records.loc[pid]

    base, effects, pred = icc_effects(player,meta,tree)
    name = "XGBoost Tree SHAP" if tree else "Ridge centered contributions"
    result = [f"{name} for {player.batter}", icc_caption(player,meta,base,pred,tree)]
    for key,value in effects.sort_values(key=abs,ascending=False).items():
        result.append(f"{key}: {value:+.4f} rating points")
    return "\n".join(result)


# ─── TOOL 4: HEAD TO HEAD ─────────────────────────────────────────────────────
@tool
def head_to_head_tool(player1: str, player2: str) -> str:
    """Compare two ODI batters across all metrics.
    Use this when user asks to compare two players."""

    first, error = registry.lookup(player1)
    if error:
        return error
    second, error = registry.lookup(player2)
    if error:
        return error
    if first == second:
        return "Choose two different batters."
    p1, p2 = records.loc[first], records.loc[second]

    metrics = ['FINAL_SCORE', 'PPI', 'CFS', 'ENS',
               's1_score', 's2_score', 's3_score', 's4_score',
               'c1_score', 'c2_score', 'c3_score',
               'career_avg', 'era_adj_avg']

    result = [f"Head to Head: {p1['batter']} (#{int(p1['FINAL_RANK'])}) vs {p2['batter']} (#{int(p2['FINAL_RANK'])})"]
    result.append(score_gap(p1,p2))
    for row in (p1,p2):
        result.append(f"{row.batter} · {int(row.career_runs)} recorded runs, {int(row.innings)} innings, "
                      f"strike rate {100*row.career_runs/row.balls:.2f}, WPA {row.total_wpa:+.4f}")
    result.append("Metric counts overlap and do not determine rank.")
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

    pid, error = registry.lookup(player_name)
    if error:
        return error
    matches = similarity_df.loc[similarity_df.batter_id.eq(pid)].sort_values("rank")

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

    era_data = {int(v.Year):(v.Runs_per_ball,v.Era_difficulty) for v in eras.itertuples()}

    if year not in era_data:
        return f"Year {year} not in dataset (2002-2026 only)."

    rpb, difficulty = era_data[year]
    rpo = round(rpb * 6, 3)

    assessment = ("lower scoring" if difficulty > 1 else
                  "higher scoring" if difficulty < 1 else "at the mean") + " relative to the yearly mean"
    if year in (eras.Year.min(),eras.Year.max()):
        assessment += " (partial year)"

    return (
        f"Era Analysis for {year}:\n"
        f"  Off-bat runs per six balls faced: {rpo}\n"
        f"  Era difficulty factor: {difficulty:.5f}\n"
        f"  Assessment: {assessment}\n"
        f"  Mean yearly rate: {6*eras.Runs_per_ball.mean():.3f} (factor = 1.0)"
    )

@tool
def player_timeline(player_name: str) -> str:
    """First and last observed batting dates and distinct matches batted."""
    pid, error = registry.lookup(player_name)
    if error:
        return error
    t = timeline_df[timeline_df.batter_id.eq(pid)].sort_values(["match_date","match_id"])
    if t.empty:
        return "No recorded batting appearances."
    a,b = t.iloc[0],t.iloc[-1]
    years = (pd.Timestamp(b.match_date)-pd.Timestamp(a.match_date)).days / 365.25
    return (f"{registry.labels[pid]} · {t.match_id.nunique()} recorded matches batted over {years:.1f} years.\n"
            f"First recorded batting appearance {a.match_date} at {a.venue}.\n"
            f"Last recorded batting appearance {b.match_date} at {b.venue}.\n"
            "These dates cannot confirm an official debut, retirement or last ODI.")

# ─── RAG SETUP ────────────────────────────────────────────────────────────────
@lru_cache(maxsize=1)
def build_rag_collections():
    player_docs = []

    for _, row in master_df.iterrows():

        doc = f"""
        Player: {row['batter']} Overall Rank: #{int(row['FINAL_RANK'])}
        Score: {row['FINAL_SCORE']:.2f}
        PPI: {row['PPI']:.2f}
        CFS: {row['CFS']:.2f}
        ENS: {row['ENS']:.2f}
        Recorded runs: {int(row['career_runs'])}
        Observed average: {row['career_avg']:.2f}
        Era Adjusted Average: {row['era_adj_avg']:.2f}
        Early Collapse Score: {row['s1_score']:.2f}
        Contested Chase Score: {row['s2_score']:.2f}
        World Cup Score: {row['s3_score']:.2f}
        Chase Recovery Score: {row['s4_score']:.2f}
        WPA score: {row['c1_score']:.2f}
        Total attributed WPA: {row['total_wpa']:.4f}
        Top-score impact score: {row['c2_score']:.2f}
        Dominance Score: {row['c3_score']:.2f}

        """.strip()
        player_docs.append(doc)

    # Preserve locally cached MiniLM. Offline installations can still search all cards.
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"local_files_only":True})
        backend = "minilm"
    except (ImportError, OSError, RuntimeError, ValueError):
        from sklearn.feature_extraction.text import TfidfVectorizer
        index = TfidfVectorizer().fit(player_docs)

        class LocalEmbeddings:
            def embed_documents(self,texts):
                return index.transform(texts).toarray().tolist()

            def embed_query(self,text):
                return self.embed_documents([text])[0]

        embeddings = LocalEmbeddings()
        backend = "tfidf"

    ids = master_df.batter_id.tolist()
    # Chroma 1.5.9 can terminate the Windows 3.11 interpreter during native
    # upsert. The same embeddings fit comfortably in memory for this cohort.
    if sys.platform == "win32" and sys.version_info[:2] == (3, 11):
        player_vectorstore = InMemoryVectorStore(embedding=embeddings)
        player_vectorstore.add_texts(player_docs, ids=ids)
    else:
        from langchain_community.vectorstores import Chroma
        player_vectorstore = Chroma.from_texts(
            texts=player_docs, embedding=embeddings, ids=ids,
            collection_name="players_"+backend+"_"+meta["hashes"]["players.parquet"][:16])
    return player_vectorstore, embeddings


# ─── TOOL 7: RAG SEARCH ───────────────────────────────────────────────────────
def player_cards(store, ids):
    if isinstance(store, InMemoryVectorStore):
        return {doc.id:doc.page_content for doc in store.get_by_ids(ids)}
    result = store.get(ids=ids)
    return dict(zip(result["ids"],result["documents"]))


def create_rag_tool(vectorstore=None):
    @tool
    def player_knowledge_search(query: str) -> str:
        """Search the CricMetric-AI knowledge base for player analysis.
        Use this for detailed questions about specific players, comparisons,
        or when you need rich context about a player's performance profile."""

        pid, error = registry.lookup(query)
        if pid is None and key(query) not in SEARCH_TOPICS:
            return error
        try:
            store = vectorstore if vectorstore is not None else build_rag_collections()[0]
            if pid:
                card = player_cards(store,[pid]).get(pid)
                if card and card.startswith("Player: "+registry.labels[pid]+" "):
                    return card
                return "Document search unavailable for this player."
            docs = store.similarity_search(query,k=3)
            return "Related cards only. For leaders use rankings.\n" + "\n\n".join(d.page_content for d in docs)
        except (ImportError, OSError, ValueError, RuntimeError):
            return "Document search unavailable. Use the structured player tools and disclose this limitation."

    return player_knowledge_search


SEARCH_TOPICS = {"dominance","early collapse","contested chase","chase recovery","world cup","wpa"}

# Bind names before routing. Never let generated arguments change identity or values.
METRICS = {"early collapse":"s1_score","contested chase":"s2_score",
           "world cup":"s3_score","chase recovery":"s4_score","wpa score":"c1_score",
           "top score impact":"c2_score","dominance":"c3_score",
           "ppi":"PPI","pressure":"PPI","cfs":"CFS","ens":"ENS",
           "final score":"FINAL_SCORE","overall":"FINAL_SCORE"}
METRICS.update({k:f"{k}_score" for k in ("s1","s2","s3","s4","c1","c2","c3")})
UNKNOWN = "Player not found among qualified batters. Use the name shown in Rankings."
UNSUPPORTED = ("I cannot verify that from the available ODI records. Try a qualified batter's "
               "rank, runs, average, timeline, similarity or a comparison.")
PREFIX = set("""the of for by to like about with and or vs versus against than between
compare comparing above below over under ahead behind does did is was are has have on
from as rank ranks ranked player batter batsman cricketer show explain me tell give how why
who what can get find profile stats statistics details please score rating average runs
similarity similar career timeline odi what about wins beat beats outperform outscore
outperforming include regarding breakdown analyze analyse name called named at where when
which plays played player1 player2 evaluate performance review do would contrast better worse by between higher lower compare both rated rate put was scored""".split())


def identify(question):
    text = re.sub(r"['’]s\b","",question,flags=re.I)
    words = key(text).replace("head to head","compare").split()
    ids, rest = [], []
    i = 0
    while i < len(words):
        for end in range(min(i+registry.width,len(words)),i,-1):
            name = " ".join(words[i:end])
            if name in {"how","chase"} and len(words)>1:
                continue
            if name not in registry.names:
                continue
            if i and words[i-1] not in PREFIX and not words[i-1].isdigit():
                return [], "", UNKNOWN
            pid,error = registry.lookup(name)
            if error:
                return [], "", error
            ids.append(pid)
            rest.append("batter")
            i = end
            break
        else:
            rest.append(words[i])
            i += 1
    return ids, " ".join(rest), None


PROFILE_WORDS = set("why explain stats statistics rank ranks ranking ranked score scores profile details record performance ppi cfs ens".split())
FACT_WORDS = set("runs average avg strike sr balls dismissals innings matches appearances games odis wpa".split())
OUT_OF_SCOPE = set("""ipl t20 t20i tests test centuries century hundreds fifties wickets
    catches sixes fours salary age fastest highestscore bowling forecast predict predictions
    future opposition opponent boundaries venue overseas inningswise""".split())


def summary(pid,terms=None):
    """Lead with the requested figures. Reserve the complete breakdown for a profile."""
    s = json.loads(stats_fetcher.invoke(pid))
    if terms and not terms & PROFILE_WORDS:
        facts = []
        if "runs" in terms:
            facts.append(f"{s['career_runs']} recorded runs")
        if terms & {"average","avg"}:
            facts.append(f"Observed batting average {s['career_avg']:.2f} "
                         f"({s['career_runs']} runs / {s['dismissals']} dismissals)")
            if terms & {"adjusted","era"}:
                facts.append(f"Era-adjusted average {s['era_adj_avg']:.2f}")
        if terms & {"strike","sr","balls","dismissals"}:
            facts.append(f"Strike rate {s['strike_rate']:.2f} · {s['balls_faced']} balls faced · "
                         f"{s['dismissals']} dismissals")
        if terms & {"innings","matches","appearances","games","odis"}:
            facts.append(f"{s['innings']} recorded innings in {s['matches_batted']} matches batted. "
                         "Total international caps cannot be inferred.")
        if "wpa" in terms:
            facts.append(f"Total attributed WPA {s['total_wpa']:+.4f} · C1 score {s['c1_wpa_score']:.2f}/100")
        if facts:
            return s["name"]+" · "+" · ".join(facts)
    lines = [f"{s['name']} · {s['ranking_reason']}",
             f"PPI {s['PPI']:.2f} · CFS {s['CFS']:.2f} · ENS {s['ENS']:.2f}",
             f"Recorded runs {s['career_runs']} · {s['innings']} innings · {s['matches_batted']} matches batted",
             f"{s['balls_faced']} balls faced · {s['dismissals']} dismissals · "
             f"Average {s['career_avg']:.2f} · Strike rate {s['strike_rate']:.2f}",
             f"Era-adjusted average {s['era_adj_avg']:.2f} · Total attributed WPA {s['total_wpa']:+.4f}",
             "Pressure scores (qualifying innings)"]
    for i,label in enumerate(["early_collapse","contested_chase","world_cup","chase_recovery"],1):
        count = s["pressure_innings"][i-1]
        value = s[f"s{i}_{label}"]
        lines.append(f"S{i} {label.replace('_',' ')} {value:.2f} ({count}" +
                     (", pooled estimate)" if not count else ")"))
    lines.append(f"C1 WPA score {s['c1_wpa_score']:.2f} · C2 top-score impact {s['c2_top_score']:.2f} · "
                 f"C3 dominance {s['c3_dominance']:.2f}")
    return "\n".join(lines)


def metric_for(text):
    return next((value for label,value in METRICS.items()
                 if " "+label+" " in " "+text+" "),None)


def method(text):
    if "dominance" in text or "c3" in text:
        return ("C3 combines scaled opportunity-adjusted dominance (80%) and innings volume (20%). "
                "A dominant innings supplies at least 25%, 30%, 35% or 40% of team batting runs "
                "for totals below 100, 100–199, 200–299 or 300+ respectively. C3 contributes 25% of CFS.")
    if "icc" in text or "ridge" in text or "shap" in text:
        return (f"Retrospective ICC comparison for {meta['targets']} players. Ridge five-fold R² "
                f"{meta['ridge']['r2']:.3f}, MAE {meta['ridge']['mae']:.2f} rating points. "
                "Tree SHAP explains XGBoost estimates. Neither model sets the leaderboard.")
    return ("Final score = 35% PPI + 35% CFS + 30% ENS. PPI uses early collapse, contested chase, "
            "World Cup and winning chase recovery. CFS uses individual win probability added (WPA), "
            "top-score impact and dominance. ENS uses adjusted average, run volume and opposition quality. "
            "Equal rounded scores share a rank.")


class Assistant:
    def __init__(self):
        self.tools = [stats_fetcher,ranking_tool,shap_explainer_tool,head_to_head_tool,
                      similarity_tool,era_comparator,player_timeline,create_rag_tool()]

    @lru_cache(maxsize=1)
    def router(self):
        return ChatGroq(model="openai/gpt-oss-120b",temperature=0,timeout=12,max_retries=0).bind_tools(self.tools)

    def route(self,text,pid):
        # Unusual phrasing only. Ignore generated prose and tool arguments.
        if not os.getenv("GROQ_API_KEY"):
            return UNSUPPORTED
        try:
            calls = self.router().invoke([
                ("system","Select one tool for this masked batter question. Use 'batter' as name. "
                 "If unsupported, do not call a tool. Never supply facts."),
                ("human",text)]).tool_calls
        except Exception:
            return UNSUPPORTED
        if not calls or len(calls)!=1:
            return UNSUPPORTED
        name = calls[0].get("name")
        if name=="stats_fetcher":
            return summary(pid)
        if name in ("player_timeline","similarity_tool"):
            return next(t for t in self.tools if t.name==name).invoke(pid)
        if name=="player_knowledge_search":
            return self.tools[-1].invoke(pid)
        return UNSUPPORTED

    def invoke(self,request):
        question = request["input"].strip()
        history = request.get("chat_history",[])
        result = self.answer(question,history)
        return {"output":result.replace("\n","  \n")+"\n\n"+scope}

    def answer(self,question,history):
        ids,text,error = identify(question)
        if error:
            return error
        terms = set(text.split())
        if terms & OUT_OF_SCOPE or "highest score" in text:
            return UNSUPPORTED
        followup = not ids and terms & {"his","him","he","their","them"}
        if followup:
            for role,msg in reversed(history):
                if role=="user":
                    previous,prior,problem = identify(msg)
                    if problem or len(previous)>1:
                        break
                    if previous:
                        ids=previous
                        break
                    if not set(prior.split()) & {"his","him","he","their","them"}:
                        break
            if not ids:
                return "Please name one batter."
        years = [int(n) for n in re.findall(r"\b(?:19|20)\d{2}\b",text)]
        if years:
            if ids or len(years)>2 or not terms & {"era","year","scoring","harder","easier","difficulty","rate"}:
                return UNSUPPORTED
            context = "\n\n".join(era_comparator.invoke({"year":year}) for year in years)
            if len(set(years))==2 and set(years).issubset(set(eras.Year)):
                rates = eras[eras.Year.isin(years)].sort_values("Runs_per_ball")
                if rates.Runs_per_ball.nunique()==2:
                    context = f"{int(rates.Year.iloc[0])} had the lower recorded scoring rate.\n" + context
            return context
        if len(ids)==1 and "against" in terms:
            return "Opponent splits are unavailable. I can show a player's full recorded average."
        if ids and terms & {"versus","vs","compared","compare","than","above","below","between"} and len(ids)<2:
            return "Please name two qualified batters for comparison. Opponent splits are unavailable."
        if ids and terms & {"during","since","after","before","yesterday","today","season","tournament","venue","home","away","opponent","opposition"}:
            return UNSUPPORTED
        if (not followup and len(ids)==1 and terms & {"and","or"} and not text.endswith("batter")
                and not terms & (PROFILE_WORDS | FACT_WORDS | {"career","like","timeline"})):
            return "Please name two qualified batters for comparison."
        if len(ids)>2:
            return "Choose two batters for a comparison."
        if len(ids)==2:
            return head_to_head_tool.invoke(dict(player1=ids[0],player2=ids[1]))
        metric = metric_for(text)
        if not ids:
            if re.fullmatch(r"(?:who (?:is |ranks )?)?(?:the )?(?:overall )?(?:ranked |rank |number |no )?(?:one|first|1|leader)(?: batter| player)?",text):
                return ranking_tool.invoke(dict(metric="FINAL_SCORE",top_n=1))
            if terms & {"top","best","highest","leaders","leaderboard","rankings"}:
                if not metric and terms & {"runs","average","wpa","strike","innings","balls","matches"}:
                    return UNSUPPORTED
                if not metric and terms - set("who are the is top best highest leaders leaderboard rankings odi player players batter batters batsman batsmen overall ranked rank show me give please list in cricket".split()) - {t for t in terms if t.isdigit()}:
                    return UNSUPPORTED
                match = re.search(r"\btop\s*(-?\d+)",question,re.I)
                count = int(match[1]) if match and len(match[1])<8 else (0 if match else 10)
                return ranking_tool.invoke(dict(metric=metric or "FINAL_SCORE",top_n=count))
            if (metric or terms & {"wpa","shap","icc","ridge","methodology","formula"}) and not terms & {"of","for"}:
                return method(text)
            return UNKNOWN
        pid = ids[0]
        if ("world cup" in text and terms & {"runs","average","matches","strike","innings"}) or (
                terms & {"first","last","latest"} and terms & {"runs","score","average","scores","rate","stats"}):
            return UNSUPPORTED
        if terms & {"first","last","latest","when","debut","timeline","retirement","retired","span"}:
            return player_timeline.invoke(pid)
        if terms & {"similar","similarity","like","resembles","closest","nearest"}:
            return similarity_tool.invoke(pid)
        if terms & {"icc","shap","ridge","xgboost"} and "world cup" not in text:
            if terms & {"actual","official","current","real","rank","ranking"}:
                return UNSUPPORTED
            return shap_explainer_tool.invoke(dict(player_name=pid,tree=bool(terms & {"shap","xgboost"})))
        if terms & {"card","document","retrieval"}:
            return self.tools[-1].invoke(pid)
        if metric or text in {"batter","what about batter","how about batter"} or terms & (PROFILE_WORDS | FACT_WORDS | {"career","tell"}):
            explanation = method(text)+"\n" if terms & {"explain","why","calculated"} else ""
            return explanation + summary(pid,None if metric else terms)
        return self.route(text,pid)


def create_cricmetric_agent():
    return Assistant()
