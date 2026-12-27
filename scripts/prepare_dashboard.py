"""Build a self-contained Streamlit snapshot without overwriting research or live tables."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

if __package__:
    from .compare_icc import dashboard_fit
    from .build_state import batting_appearances
    from .evaluate_rankings import FEATURES, read
else:
    from compare_icc import dashboard_fit
    from build_state import batting_appearances
    from evaluate_rankings import FEATURES, read

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(root=ROOT, out=None):
    data = root/"data/processed"
    research = data/"rankings"
    out = out or data/"dashboard"
    # Source hashes in inputs.json use the originating machine's separators.
    for filename, expected in json.loads((research/"inputs.json").read_text()).items():
        path = root/filename.replace("\\", "/")
        if sha(path) != expected:
            raise ValueError(f"Ranking inputs changed: {path.name}. Rebuild the research tables first.")
    players = read(research/"master_player_features.csv")
    coverage = read(research/"coverage.csv")
    common = ["batter_id","batter","innings","wpa_innings",*[f"s{i}_innings" for i in range(1,5)]]
    pd.testing.assert_frame_equal(players[common],coverage[common])
    players = players.join(coverage.set_index("batter_id")[[
        "first","last","missing_ppi_contexts","zero_ball_innings","partner_only_not_out"
    ]],on="batter_id",validate="one_to_one")
    if not players.batter.is_unique or not players.FINAL_RANK.eq(
            players.FINAL_SCORE.rank(method="min",ascending=False)).all():
        raise ValueError("Inconsistent display names or competition ranks")
    np.testing.assert_allclose(players.FINAL_SCORE,.35*players.PPI+.35*players.CFS+.30*players.ENS,
                               atol=.005001)
    # The same stable ordering as the research export, verified for all five neighbours.
    from sklearn.metrics.pairwise import cosine_similarity
    sim = read(research/"player_similarity.csv")
    mat = cosine_similarity(players[FEATURES])
    np.fill_diagonal(mat,-np.inf)
    i = np.repeat(np.arange(len(players)),5)
    j = np.argsort(-mat,axis=1,kind="stable")[:,:5].ravel()
    np.testing.assert_array_equal(sim.batter_id,players.batter_id.to_numpy()[i])
    np.testing.assert_array_equal(sim.similar_id,players.batter_id.to_numpy()[j])
    np.testing.assert_array_equal(sim["rank"],np.tile(np.arange(1,6),len(players)))
    np.testing.assert_allclose(sim.similarity,mat[i,j].round(4))
    for col in ("batter","FINAL_SCORE","FINAL_RANK"):
        np.testing.assert_array_equal(sim["similar_batter" if col=="batter" else col],players[col].to_numpy()[j])
    matches = read(data/"state/matches.csv")
    x = pd.read_parquet(data/"state/deliveries.parquet",columns=[
        "match_id","innings","batter_id","non_striker_id","dismissed_id","second_dismissed_id",
        "regulation","year","runs_off_bat","ball_faced"])
    n_events = len(x)
    x = x[x.regulation]
    timeline = batting_appearances(x).merge(matches[["match_id","match_date","year","venue"]],
        on="match_id",validate="many_to_one").merge(players[["batter_id","batter"]],
        on="batter_id",validate="many_to_one")
    timeline = timeline.sort_values(["match_date","match_id","innings","batter_id"]).reset_index(drop=True)
    g = timeline.groupby("batter_id")
    np.testing.assert_array_equal(g.size().loc[players.batter_id],players.innings)
    for col in ["first","last"]:
        np.testing.assert_array_equal(g.match_date.agg(col).loc[players.batter_id],players[col])
    era = x.groupby("year").agg(runs=("runs_off_bat","sum"),balls=("ball_faced","sum"))
    era["Runs_per_ball"] = era.runs/era.balls
    era["Era_difficulty"] = era.Runs_per_ball.mean()/era.Runs_per_ball
    era = era.rename_axis("Year").reset_index()
    icc = read(research/"icc_correlations.csv").query(
        "version=='revised' and target=='Rating' and field=='FINAL_SCORE'").iloc[0]
    fit = read(research/"icc_metrics.csv").query(
        "version=='revised' and fold=='pooled' and model=='xgb'").iloc[0]
    wp = read(data/"ranking_review/model_checks.csv").query(
        "sample=='temporal' and segment=='all' and model=='innings_logistic'").iloc[0]
    meta = dict(ridge=dashboard_fit(players,research),matches=len(matches),events=n_events,start=matches.match_date.min(),
                end=matches.match_date.max(),pearson=float(icc.pearson),targets=int(icc.n),
                xgb_r2=float(fit.r2),auc=float(wp.auc),features=FEATURES,
                cutoff=int(read(data/"state/batting.csv").query("balls>0").balls.quantile(.75)))
    out.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=out) as folder:
        folder = Path(folder)
        for name,table in [("players",players),("similarity",sim),("timeline",timeline),("era",era)]:
            table.to_parquet(folder/(name+".parquet"),index=False)
        model = "icc_xgb.json"
        (folder/model).write_bytes((research/model).read_bytes())
        meta["hashes"] = {f.name:sha(f) for f in sorted(folder.iterdir())}
        manifest = folder/"manifest.json"
        manifest.write_text(json.dumps(meta,indent=2))
        for name in meta["hashes"]:
            (folder/name).replace(out/name)
        manifest.replace(out/manifest.name)
    print(f"Dashboard: {len(players)} players, {len(sim)} neighbours, {len(timeline)} batting innings")


if __name__ == "__main__":
    build()
