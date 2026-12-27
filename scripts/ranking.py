"""Cross-fitted ODI event attribution and retrospective ranking."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, log_loss

if __package__:
    from .build_state import batting_appearances
else:
    from build_state import batting_appearances

ROOT = Path(__file__).resolve().parents[1]
KEY = ["match_id", "innings"]
ID = "batter_id"
MEMBERS = {"Australia", "England", "India", "Pakistan", "South Africa", "New Zealand",
           "Sri Lanka", "West Indies", "Bangladesh", "Zimbabwe", "Afghanistan", "Ireland"}


def design(x, innings, before=False):
    wk = x.wickets_before if before else x.cumulative_wickets
    used = x.legal_before if before else x.balls_bowled
    runs = x.runs_before if before else x.cumulative_runs
    if innings == 1:
        return np.column_stack([runs, used, wk]).astype(float)
    left, need = 300-used, (x.target-runs).clip(lower=0)
    # One neutral over regularizes rates at the end of short chases.
    return np.column_stack([need, wk, np.log((need+5)/(left+6))]).astype(float)


def last_over(frame):
    """Only states from deliveries beginning in the 50th over of a standard chase."""
    return frame[frame.innings.eq(2) & frame.legal_before.between(294,299)]


def probabilities(x, plan, wp):
    from threadpoolctl import threadpool_limits
    folds = x.match_id.map(plan.fold)
    if folds.isna().any() or set(x.match_id) != set(plan.index):
        raise ValueError("State and split populations differ")
    records = []
    x["post"] = np.nan
    x["start"] = np.nan
    for inn in (1, 2):
        z = x[x.innings.eq(inn)]
        live = ~(z.innings_end & (inn == 2))
        X, y = design(z, inn), z.batting_team_won.to_numpy(dtype=int)
        first = z.delivery.eq(1)
        for k in [0,1,2,3,4,"time"]:
            if k == "time":
                tr = z.year.lt(2019)
                te = z.year.between(2022,2025)
            else:
                f = folds.loc[z.index]
                tr, te = ~f.isin([k,(k+1)%5]), f.eq(k)
            tr = tr & live
            if set(z.match_id[tr]) & set(z.match_id[te]):
                raise ValueError("Training match in evaluation")
            with threadpool_limits(limits=1):
                model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
                model.fit(X[tr], y[tr])
                p = model.predict_proba(X[te])[:,1]
            result = z[te].copy()
            result["post"] = p
            evaluate = result[live.loc[result.index]]
            records.append(evaluate[KEY+["delivery","post","batting_team_won","balls_bowled","legal_before",
                                          "runs_off_bat","extras","wickets_on_ball"]].assign(
                                              sample="temporal" if k=="time" else "grouped"))
            if k != "time":
                x.loc[result.index, "post"] = p
                opening = z[first & te]
                x.loc[opening.index,"start"] = model.predict_proba(design(opening,inn,True))[:,1]
    scores = []
    for sample,a in pd.concat(records).groupby("sample"):
        files = ["2022"] if sample=="temporal" else [f"group{i}" for i in range(5)]
        old = pd.concat([pd.read_parquet(wp/(f+".parquet"),columns=KEY+["delivery","logistic"])
                         for f in files])
        b = a.merge(old, on=KEY+["delivery"], validate="one_to_one", how="left")
        if b.logistic.isna().any():
            raise ValueError("Missing comparison state")
        for name, g in [("all",b),("first_innings",b[b.innings==1]),("chase",b[b.innings==2]),
                        ("opening_four",b.query("innings==1 and delivery==1 and extras==0 and runs_off_bat==4")),
                        ("last_over",last_over(b))]:
            y = g.batting_team_won.to_numpy(dtype=int)
            for model in ["logistic","post"]:
                p = g[model].to_numpy(float)
                scores.append(dict(sample=sample,segment=name,model=model,rows=len(y),mean=p.mean(),
                                   actual=y.mean(),auc=roc_auc_score(y,p) if len(set(y))>1 else np.nan,
                                   brier=np.mean((p-y)**2),loss=log_loss(y,np.clip(p,1e-15,1-1e-15),labels=[0,1])))
    return pd.DataFrame(scores)


def attribute(x):
    terminal = x.innings.eq(2) & x.innings_end
    x.loc[terminal,"post"] = x.loc[terminal,"batting_team_won"].astype(float)
    x["pre"] = x.groupby(KEY).post.shift().where(x.delivery.ne(1),x.start)
    if x[["pre","post"]].isna().any().any():
        raise ValueError("Unscored event")
    x["change"] = x.post-x.pre
    ordinary = x.wicket_type.eq("") | (x.bowler_wickets.eq(1) & x.dismissed_id.eq(x.batter_id)
                                       & x.wickets_on_ball.eq(1))
    clean = ordinary & x.extras.eq(0) & x.is_legal
    x["credited"] = clean
    x["wpa"] = x.change.where(clean,0.)
    x["residual"] = x.change-x.wpa
    check = x.groupby(KEY).agg(opening=("pre","first"),closing=("post","last"),
                               players=("wpa","sum"),team=("residual","sum"))
    np.testing.assert_allclose(check.players+check.team,check.closing-check.opening,atol=1e-10)
    # The two models have different intercepts. Keep their reset out of player WPA.
    first = check.xs(1,level="innings")
    second = check.xs(2,level="innings")
    check["reset_to_chase"] = 0.
    check.loc[check.index.get_level_values("innings")==2,"reset_to_chase"] = (
        second.opening + first.closing.reindex(second.index) - 1).to_numpy()
    return check


def state(data):
    wp = data/"wp_evaluation"
    path = data/"state/deliveries.parquet"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=json.loads((wp/"run.json").read_text())["input_sha256"]:
        raise ValueError("Run scripts/evaluate_wp.py on this snapshot")
    cols = KEY+[ID,"non_striker_id","delivery","batting_team","match_winner","year","world_cup","is_legal",
                "runs_off_bat","extras","wides","noballs","wicket_type","dismissed_id",
                "second_dismissed_id","bowler_wickets","wickets_on_ball","wickets_before",
                "legal_before","runs_before","cumulative_runs","cumulative_wickets","balls_bowled",
                "target","innings_end","state_eligible","batting_team_won"]
    x = pd.read_parquet(path, columns=cols,filters=[("regulation","=",True)])
    plan = pd.read_csv(wp/"match_splits.csv",dtype={"match_id":str}).set_index("match_id")
    if not plan.index.is_unique or set(plan.fold) != set(range(5)):
        raise ValueError("Invalid match fold plan")
    z = x[x.state_eligible].copy()
    if not z.year.eq(z.match_id.map(pd.to_datetime(plan.match_date).dt.year)).all():
        raise ValueError("Match years changed")
    scores = probabilities(z,plan,wp)
    check = attribute(z)
    return x,z,check,scores


def aggregate(x,z,m):
    """Sufficient statistics by batter and innings for ranking and sensitivity checks."""
    keys = KEY+[ID]
    x = x.copy()
    x["faced"] = x.wides.eq(0).astype(int)
    x["charged"] = x.runs_off_bat+x.wides+x.noballs
    x["legal"] = x.is_legal.astype(int)
    totals = x.groupby(KEY).agg(team=("batting_team","first"),year=("year","first"),
        wc=("world_cup","first"),win=("batting_team_won","first"),bat=("runs_off_bat","sum"),
        faced=("faced","sum"),charged=("charged","sum"),legal=("legal","sum"),wk=("bowler_wickets","sum"))
    totals["opp"] = np.where(totals.team.eq(totals.index.get_level_values(0).map(m.team1)),
                            totals.index.get_level_values(0).map(m.team2),
                            totals.index.get_level_values(0).map(m.team1))
    totals["win"] = totals.win.astype(float)
    a = x.groupby(keys).agg(runs=("runs_off_bat","sum"),balls=("faced","sum"))
    out = pd.concat([x.loc[x[k].ne(""),KEY+[k]].rename(columns={k:ID})
                     for k in ["dismissed_id","second_dismissed_id"]])
    # Include a non-striker who never faces a delivery. Keep situation and
    # attribution joins below restricted to actual events, never zero-fill them.
    index = pd.MultiIndex.from_frame(batting_appearances(x)).sort_values()
    a["striker_events"] = x.groupby(keys).size()
    a = a.reindex(index, fill_value=0)
    a["outs"] = out.groupby(keys).size().reindex(index, fill_value=0)
    top = a.runs.eq(a.groupby(KEY).runs.transform("max")) & a.runs.gt(0)
    a["share"] = top/top.groupby(KEY).transform("sum").clip(lower=1)
    chase = x.innings.eq(2)
    pressure = x.wickets_before.ge(3)
    masks = [~chase & pressure & x.legal_before.lt(120),
             chase & x.legal_before.ge(180) & x.target.ge(250).fillna(False),
             chase & pressure & x.legal_before.lt(150)]
    for i, mask in zip([1,2,4],masks):
        part = x[mask & x.faced.eq(1)].groupby(keys).runs_off_bat.agg(["sum","size"])
        a = a.join(part.rename(columns={"sum":f"r{i}","size":f"b{i}"}))
    a = a.join(z.groupby(keys).agg(wpa=("wpa","sum"),credited=("credited","sum"),
                                    span_start=("post","first"),span_end=("post","last")))
    a["span"] = a.span_end-a.span_start
    return a.reset_index(), totals.reset_index()


def norm(v):
    width = v.max()-v.min()
    return 100*(v-v.min())/width if width>0 else pd.Series(50.,index=v.index)


def shrink(value,count,k):
    return (value+k*value.sum()/count.sum())/(count+k)


def role_residuals(q, outcome, folds=None):
    """Estimate position and innings effects from within-player variation only.

    Exclude a batter (or validation fold) by subtracting its sufficient statistics
    from the pooled normal equations. The intercept centers the reference at its
    observed mean. No special handling of individual names or teams.
    """
    x = np.column_stack([q.entry.eq(i) for i in (1,2,3)] + [q.innings.eq(2)]).astype(float)
    data = np.column_stack([x,q[outcome].astype(float)])
    means = pd.DataFrame(data).groupby(q[ID].to_numpy()).transform("mean").to_numpy()
    centered = data - means
    groups = q[ID] if folds is None else q[ID].map(folds)
    if groups.isna().any():
        raise ValueError("Unknown player fold")
    codes, labels = pd.factorize(groups)
    def others(values):
        totals = np.zeros((len(labels), *values.shape[1:]))
        np.add.at(totals, codes, values)
        return totals.sum(axis=0) - totals
    products = others(centered[:,:4,None] * centered[:,None,:])
    beta = np.linalg.pinv(products[:,:,:4]) @ products[:,:,4:]
    ref = others(data) / others(np.ones((len(q),1)))
    expected = ref[codes,4] + ((x-ref[codes,:4])*beta[codes,:,0]).sum(axis=1)
    return pd.Series(data[:,4]-expected,index=q.index)


def opportunity(frame, outcome, cohort, k):
    q = frame.loc[frame[ID].isin(cohort) & frame.entry.notna()]
    residual = role_residuals(q, outcome).groupby(q[ID])
    return (residual.sum() / (residual.count() + k)).reindex(cohort, fill_value=0.)


def rank(a,t,names,prior=1.,won_only=True,span=False,zero=False,all_scale=False, include_all=False, min_wpa=1,
         roles=False, average_prior=0):
    b = a.merge(t,on=KEY,validate="many_to_one")
    career = b.groupby(ID).agg(career_runs=("runs","sum"),balls=("balls","sum"),
                                dismissals=("outs","sum"),innings=("runs","size"))
    cut = int(career.loc[career.balls.gt(0),"balls"].quantile(.75))
    qualified = career.balls.ge(cut)
    d = career.copy() if all_scale else career[qualified].copy()
    d["batter"] = names.reindex(d.index)
    d["career_avg"] = d.career_runs/d.dismissals.replace(0,np.nan)
    if all_scale:
        d["career_avg"] = d.career_avg.fillna(d.career_runs)

    def total(df, **kwargs):
        return df.groupby(ID).agg(**kwargs).reindex(career.index,fill_value=0).astype(float)

    def scale(s):
        return norm(s.reindex(d.index))

    def score(count, *pieces):
        result = sum(weight*scale(v) for weight,v in pieces)
        if zero:
            result = result.where(count.reindex(d.index).gt(0),0.)
        return result.round(2)

    for i in (1,2,4):
        subset = b[b[f"b{i}"].gt(0)]
        if i==4 and won_only:
            subset = subset[subset.win.eq(1)]
        q = total(subset,r=(f"r{i}","sum"),n=("runs","size"),balls=(f"b{i}","sum"),wins=("win","sum"))
        d[f"s{i}_innings"] = q.n
        rpi = shrink(q.r,q.n,(30 if i==1 else 20)*prior)
        sr = shrink(q.r,q.balls,200*prior)
        if i==1:
            v = score(q.n,(.45,rpi),(.35,sr),(.20,q.n))
        elif i==2:
            v = score(q.n,(.35,sr),(.25,shrink(q.wins,q.n,20*prior)),(.30,rpi),(.10,q.n))
        else:
            v = score(q.n,(.50,sr),(.35,rpi),(.15,q.n))
        d[f"s{i}_score"] = v
    wc = b[b.wc].copy()
    wc["thirty"] = wc.runs.ge(30)
    q = total(wc,r=("runs","sum"),outs=("outs","sum"),n=("runs","size"),good=("thirty","sum"))
    d["s3_innings"] = q.n
    d["s3_score"] = score(q.n,(.45,shrink(q.r,q.outs,10*prior)),
                           (.35,shrink(q.good,q.n,10*prior)),(.20,q.n))
    d["PPI"] = (.25*d.s1_score+.30*d.s2_score+.25*d.s3_score+.20*d.s4_score).round(2)

    q = total(b[b.credited.ge(min_wpa)],v=("span" if span else "wpa","sum"),n=("wpa","size"),
              events=("credited","sum"))
    d["wpa_innings"],d["wpa_events"],d["total_wpa"] = q.n,q.events,q.v
    d["shrunk_wpa"] = shrink(q.v,q.n,30*prior)
    d["c1_score"] = score(q.n,(.60,q.v),(.40,d.shrunk_wpa))
    leaders = b[b.win.notna() & b.share.gt(0)].copy()
    teams = t.groupby("team").win.agg(["sum","count"])
    # Exclude the current match from the team baseline.
    ref = ((leaders.team.map(teams["sum"])-leaders.win)/
           (leaders.team.map(teams["count"])-1).replace(0,np.nan)).fillna(.5)
    leaders["excess"] = (leaders.win-ref)*leaders.share
    q = total(leaders,n=("share","sum"),v=("excess","sum"))
    d["top_credit"] = q.n
    d["c2_excess"] = q.v/(q.n+15*prior)
    if roles:
        d["leader_relative"] = opportunity(b[b.win.notna()], "share", career.index[qualified], 15*prior)
        d["c2_score"] = score(q.n,(.60,d.c2_excess),(.40,d.leader_relative))
    else:
        d["c2_score"] = score(q.n,(.60,d.c2_excess),(.40,q.n))
    bat = b[b.bat.gt(0)].copy()
    bat["dominant"] = (bat.runs/bat.bat)>=np.select(
        [bat.bat<100,bat.bat<200,bat.bat<300],[.25,.30,.35],default=.40)
    q = total(bat,n=("dominant","size"),v=("dominant","sum"))
    if roles:
        d["dominance_relative"] = opportunity(bat, "dominant", career.index[qualified], 30*prior)
        d["c3_score"] = score(q.n,(.80,d.dominance_relative),(.20,q.n))
    else:
        d["c3_score"] = score(q.n,(.80,shrink(q.v,q.n,30*prior)),(.20,q.n))
    d["CFS"] = (.40*d.c1_score+.35*d.c2_score+.25*d.c3_score).round(2)

    years = t.groupby("year")[["bat","faced","charged","legal"]].sum()
    rate = years.bat/years.faced
    b["exposure"] = b.balls*b.year.map(rate.mean()/rate)
    average = d.career_avg
    if average_prior:
        pool = career.loc[qualified,"career_runs"].sum()/career.loc[qualified,"dismissals"].sum()
        k = average_prior*prior
        average = (d.career_runs + k*pool)/(d.dismissals+k)
        d["smoothed_avg"] = average
    d["era_adj_avg"] = average*b.groupby(ID).exposure.sum()/d.balls.replace(0,1)
    d["era_adj_avg_norm"] = scale(d.era_adj_avg)
    d["volume_norm"] = scale(np.log1p(d.career_runs))
    bowl = t.groupby(["opp","year"])[["legal","charged","wk"]].sum().reset_index()
    bowl = bowl[(bowl.opp.isin(MEMBERS) | include_all) & bowl.legal.ge(bowl.legal.quantile(.25)) & bowl.wk.gt(0)].copy()
    econ = (bowl.charged/bowl.legal)/bowl.year.map(years.charged/years.legal)
    bowl["quality"] = 100-.4*norm(econ)-.6*norm(bowl.legal/bowl.wk)
    b = b.merge(bowl[["opp","year","quality"]],how="left",validate="many_to_one")
    b["imputed"] = b.runs*b.quality.isna()
    b["weighted"] = b.runs*b.quality.fillna(b.quality.mean())
    d["imputed_run_share"] = b.groupby(ID).imputed.sum()/d.career_runs.replace(0,1)
    d["opp_quality_norm"] = scale((b.groupby(ID).weighted.sum()/d.career_runs.replace(0,np.nan)).fillna(b.quality.mean()))
    d["ENS"] = (.35*d.era_adj_avg_norm+.30*d.volume_norm+.35*d.opp_quality_norm).round(2)
    d = d.loc[qualified].copy()
    d["FINAL_SCORE"] = (.35*d.PPI+.35*d.CFS+.30*d.ENS).round(2)
    d["FINAL_RANK"] = d.FINAL_SCORE.rank(method="min",ascending=False).astype(int)
    if d.isna().any().any() or not np.isfinite(d.drop(columns="batter")).all().all():
        raise ValueError("Missing or infinite ranking inputs")
    return d.sort_values(["FINAL_RANK",ID]),cut


def diagnostics(base,a,t,names,old,options=None,extra=None):
    def rerank(teams, **kw):
        return rank(a,teams,names,**{**(options or {}), **kw})[0]
    ranks = {}
    results = []
    def compare(label,alternative):
        left = base.FINAL_RANK
        right = alternative.FINAL_RANK
        ranks[label] = right.reindex(left.index)
        same = left.index.intersection(right.index)
        delta = (left[same]-right[same]).abs()
        results.append(dict(scenario=label,players=len(right),common=len(same),
            rho=left[same].corr(right[same],method="spearman"),
            top10=len(set(left[left<=10].index)&set(right[right<=10].index)),
            top50=len(set(left[left<=50].index)&set(right[right<=50].index)),
            median_move=delta.median(),max_move=delta.max(),
            leader=alternative.batter.loc[right.idxmin()]))
    compare("baseline" if options else "historical",old.dropna(subset=["FINAL_RANK"]))
    for label, alt in (extra or {}).items():
        compare(label, alt)
    for u in range(25,46,5):
        for v in range(25,46,5):
            w = 100-u-v
            if 20<=w<=40:
                scores = (base.PPI*(u/100)+base.CFS*(v/100)+base.ENS*(w/100)).round(2)
                compare(f"weights_{u}_{v}_{w}",base.assign(FINAL_RANK=scores.rank(ascending=False,method="min")))
    for label,opts in [("half_prior",dict(prior=.5)),("double_prior",dict(prior=2)),
                       ("all_chases",dict(won_only=False)),("partner_span",dict(span=True)),
                       ("members_only" if options else "all_teams",dict(include_all=not options)),("five_events",dict(min_wpa=5)),
                       ("zero_missing",dict(zero=True)),("scale_all",dict(all_scale=True))]:
        compare(label,rerank(t,**opts))
    for year in sorted(t.year.unique()):
        compare(f"omit_{year}",rerank(t[t.year.ne(year)]))
        if t.wc[t.year.eq(year)].any():
            compare(f"omit_wc_{year}",rerank(t[~(t.year.eq(year)&t.wc)]))
    if options:
        return pd.DataFrame(results), pd.DataFrame(ranks)
    return pd.DataFrame(results)


def export(data, out, a, t, options=None, extra=None):
    from sklearn.metrics.pairwise import cosine_similarity
    names = pd.read_csv(data/"state/batting.csv",dtype={ID:str}).set_index(ID).batter
    base,cut = rank(a,t,names,**(options or {}))
    if not base.batter.is_unique:
        raise ValueError("Historical display-name comparison needs identity review")
    if options:
        old = pd.read_csv(data/"ranking_review/master_player_features.csv", dtype={ID:str}).set_index(ID)
    else:
        old = pd.read_csv(data/"master_player_features.csv").set_index("batter")
        old = base[["batter"]].join(old,on="batter",validate="one_to_one")
    cols = ["PPI","CFS","ENS","FINAL_RANK","FINAL_SCORE","career_avg","career_runs"]
    features = ["s1_score","s2_score","s3_score","s4_score","c1_score","c2_score","c3_score",
                "era_adj_avg_norm","volume_norm","opp_quality_norm"]
    scores = base.copy()
    if old.FINAL_SCORE.isna().any():
        print("Some players have no historical name match")
    scores[["career_avg","era_adj_avg"]] = scores[["career_avg","era_adj_avg"]].round(2)
    scores.to_csv(out/"master_player_features.csv")
    diff = scores[["batter"]+cols+features].join(old[cols+features].add_prefix("old_"))
    diff["places_gained"] = diff.old_FINAL_RANK-diff.FINAL_RANK
    diff.to_csv(out/"comparison.csv")
    for key,components in [("PPI",features[:4]),("CFS",features[4:7]),("ENS",features[7:])]:
        frame = scores[["batter",key]+components].copy()
        frame[key+"_rank"] = frame[key].rank(method="min",ascending=False).astype(int)
        frame.sort_values(key+"_rank").to_csv(out/(key.lower()+"_scores.csv"))
    sim = cosine_similarity(scores[features])
    np.fill_diagonal(sim,-np.inf)
    i = np.repeat(np.arange(len(base)),5)
    j = np.argsort(-sim,axis=1,kind="stable")[:,:5].ravel()
    pd.DataFrame(dict(batter_id=base.index[i],batter=base.batter.to_numpy()[i],
        similar_id=base.index[j],similar_batter=base.batter.to_numpy()[j],
        rank=np.tile(np.arange(1,6),len(base)),similarity=sim[i,j].round(4),
        FINAL_RANK=base.FINAL_RANK.to_numpy()[j],FINAL_SCORE=base.FINAL_SCORE.to_numpy()[j])
        ).to_csv(out/"player_similarity.csv",index=False)
    stats = diagnostics(base,a,t,names,old,options,extra)
    if options:
        stats, ranks = stats
        ranks.to_csv(out/"scenario_ranks.csv")
    stats.to_csv(out/"stability.csv",index=False)
    print(f"{len(base)} qualified at {cut} balls. {len(stats)} comparisons.")


def build(root=ROOT,out=None):
    data = root/"data/processed"
    out = out or data/"ranking_review"
    out.mkdir(exist_ok=True,parents=True)
    x,z,check,scores = state(data)
    m = pd.read_csv(data/"state/matches.csv",dtype={"match_id":str}).set_index("match_id")
    a,t = aggregate(x,z,m)
    z[KEY+["delivery",ID,"pre","post","credited","wpa","residual"]].to_parquet(out/"events.parquet",index=False)
    check.to_csv(out/"reconciliation.csv")
    scores.replace({"model":{"post":"innings_logistic","logistic":"pooled_logistic"}}).to_csv(
        out/"model_checks.csv",index=False)
    a[KEY+[ID,"wpa","credited","span"]].dropna(subset=["wpa"]).to_csv(out/"innings_wpa.csv",index=False)
    del x,z
    export(data,out,a,t)
    return out


if __name__ == "__main__":
    build()
