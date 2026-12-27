"""Shared ranking tables for the existing Streamlit pages and agent tools."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT/"data/processed"
RAW_PATH = ROOT/"data/raw"
DASHBOARD = DATA_PATH/"dashboard"


COMPONENT_LABELS = {
    "s1_score": "S1 Early collapse", "s2_score": "S2 Contested chase",
    "s3_score": "S3 World Cup", "s4_score": "S4 Chase recovery",
    "c1_score": "C1 WPA", "c2_score": "C2 Top-score impact", "c3_score": "C3 Dominance",
    "era_adj_avg_norm": "E1 Adjusted average", "volume_norm": "E2 Run volume",
    "opp_quality_norm": "E3 Opposition",
}
# Both comparison views count the same rows. Only the three pillars set the final score.
COMPARISON_METRICS = {
    "FINAL_SCORE": "Final score", "PPI": "PPI", "CFS": "CFS", "ENS": "ENS",
    **{k: v for k, v in COMPONENT_LABELS.items() if k.endswith("_score")},
    "career_avg": "Observed average", "era_adj_avg": "Era-adjusted average",
    "career_runs": "Recorded runs",
}


def checked_bytes(folder, name, digest):
    data = (folder/name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Snapshot mismatch in {name}. Rebuild the dashboard.")
    return data


@lru_cache(maxsize=1)
def _load(folder, manifest):
    from io import BytesIO
    meta = json.loads(manifest)
    tables = []
    for key in ("players", "similarity", "timeline", "era"):
        name = key+".parquet"
        raw = checked_bytes(folder, name, meta["hashes"][name])
        tables.append(pd.read_parquet(BytesIO(raw)))
    return (*tables, meta)


def snapshot(folder=DASHBOARD):
    return _load(folder, (folder/"manifest.json").read_bytes())


@lru_cache(maxsize=1)
def icc_booster(digest):
    # Older XGBoost can silently interpret the vector intercept as 0.5.
    import xgboost as xgb
    raw = checked_bytes(DASHBOARD,"icc_xgb.json",digest)
    trained = json.loads(raw)["version"]
    if list(map(int,xgb.__version__.split(".")[:2])) < trained[:2]:
        raise ValueError("Use the XGBoost version in requirements.txt to read this ICC model.")
    model = xgb.Booster()
    model.load_model(bytearray(raw))
    model.set_param({"nthread":1})
    return model


def tree_contributions(frame,meta):
    # Native exact Tree SHAP. The final column is the bias for the same fit.
    from xgboost import DMatrix
    model = icc_booster(meta["hashes"]["icc_xgb.json"])
    data = DMatrix(frame[meta["features"]],nthread=1)
    return model.predict(data,pred_contribs=True)


def top_with_ties(frame, metric, count):
    # pandas 2.x nlargest may reorder equal values when count reaches the
    # population size. Keep snapshot order for all equal displayed scores.
    ordered = frame.sort_values(metric, ascending=False, kind="stable")
    if count <= 0:
        return ordered.iloc[:0]
    if count >= len(ordered):
        return ordered
    return ordered[ordered[metric] >= ordered[metric].iloc[count-1]]


def leaderboard(players, sort_by, count, min_ppi, min_cfs):
    valid = players[(players.PPI >= min_ppi) & (players.CFS >= min_cfs)]
    # Include the whole tie at the cutoff. Keep the stored composite rank.
    return top_with_ties(valid, sort_by, count).assign(Rank=lambda x: x.FINAL_RANK)


def active_in_era(players, timeline, start, end):
    active = timeline.loc[timeline.year.between(start, end), "batter_id"]
    return top_with_ties(players[players.batter_id.isin(active)], "ENS", 15)


def evidence(player):
    counts = [int(player[f"s{i}_innings"]) for i in range(1,5)]
    summary = " · ".join(f"S{i} {n}" for i,n in enumerate(counts,1))
    details = (f"Observed {player['first']} to {player['last']} · {int(player['innings'])} innings"
               f" · Qualifying innings by situation — {summary}")
    if not any(counts):
        details += " · Insufficient pressure evidence. All four scores use pooled estimates."
    elif 0 in counts:
        details += " · Zero observations means a pooled estimate."
    return details


def weighted(player):
    return (.35 * player.PPI, .35 * player.CFS, .30 * player.ENS)


def ranking_reason(player, cohort):
    a,b,c = weighted(player)
    score = player.FINAL_SCORE
    higher = cohort.FINAL_SCORE[cohort.FINAL_SCORE > score]
    tied = int(cohort.FINAL_SCORE.eq(score).sum())
    gap = ("Highest score." if higher.empty else
           f"Gap to next higher score {higher.min()-score:.2f}.")
    tie = f" Shared by {tied} players." if tied > 1 else ""
    return (f"35% PPI ({a:.4f}) + 35% CFS ({b:.4f}) + 30% ENS ({c:.4f}) "
            f"= {a+b+c:.4f} → {score:.2f}. Rank #{int(player.FINAL_RANK)} "
            f"with {len(higher)} higher scores after rounding.{tie} {gap}")


def score_gap(first, second):
    a,b,c = [x-y for x,y in zip(weighted(first),weighted(second))]
    return (f"{first.batter} minus {second.batter} · Weighted PPI {a:+.4f}, CFS {b:+.4f}, "
            f"ENS {c:+.4f}. Difference after rounding each score "
            f"{first.FINAL_SCORE-second.FINAL_SCORE:+.2f}.")


def icc_effects(player, meta, tree=False):
    cols = meta["features"]
    values = player[cols].astype(float)
    if tree:
        row = tree_contributions(values.to_frame().T,meta)[0]
        effects = pd.Series(row[:-1],index=cols)
        base = float(row[-1])
    else:
        fit = meta["ridge"]
        base = fit["base"]
        effects = (values - pd.Series(fit["mean"],index=cols)) * pd.Series(fit["coef"],index=cols)
    return base, effects, base + float(effects.sum())


def icc_caption(player, meta, base, pred, tree=False):
    ref = "Tree SHAP reference" if tree else "Mean fitted rating"
    status = ("Included in fit" if player.batter_id in meta["ridge"]["ids"]
              else "Outside the rated sample")
    return (f"{ref} {base:.2f} plus feature effects ({pred-base:+.2f}) gives {pred:.2f} ICC rating points "
            f"before display rounding. {status}. Full fit on {meta['targets']} players' highest usable "
            "January ratings. A retrospective estimate only. It has no effect on rank.")
