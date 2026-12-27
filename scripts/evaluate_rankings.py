"""Evaluate the final rankings against the baseline and observed ICC ratings."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

if __package__:
    from . import ranking as rk
else:
    import ranking as rk

ID, KEY = rk.ID, rk.KEY
OPTIONS = dict(roles=True, average_prior=10, include_all=True)
FEATURES = ["s1_score","s2_score","s3_score","s4_score","c1_score","c2_score","c3_score",
            "era_adj_avg_norm","volume_norm","opp_quality_norm"]


def read(path):
    return pd.read_csv(path, dtype={ID:str, "match_id":str})


def entries(x):
    # Both opening batters appear on ball one. Neither needs a tie-break.
    cols = KEY+["delivery"]
    both = pd.concat([x[cols+[k]].rename(columns={k:ID}) for k in [ID,"non_striker_id"]])
    first = both.groupby(KEY+[ID]).delivery.min().reset_index()
    pos = first.groupby(KEY).delivery.rank(method="min")
    ambiguous = first.duplicated(cols, keep=False) & first.delivery.ne(1)
    first["entry"] = pd.cut(pos.mask(ambiguous | pos.gt(11)),[0,2,4,7,11],labels=False)
    return first.set_index(KEY+[ID]).entry


def contested(a, z, low):
    # Use only pre-event information, including the state before a dismissal.
    ok = (z.innings.eq(2) & z.legal_before.ge(180) & z.wides.eq(0)
          & z.pre.between(low, 1-low))
    counts = z[ok].groupby(KEY+[ID]).runs_off_bat.agg(r2="sum",b2="size")
    return a.drop(columns=["r2","b2"]).join(counts, on=KEY+[ID],validate="one_to_one")


def check_roles(b, out):
    # Each player's reference rates are estimated without their entire player fold.
    b = b[b.entry.notna()].copy()
    b["leader"] = b.share.where(b.win.notna())
    b["dominant"] = ((b.runs/b.bat) >= np.select(
        [b.bat<100,b.bat<200,b.bat<300],[.25,.30,.35],default=.40)).astype(float).where(b.bat.gt(0))
    ids = np.sort(b[ID].unique())
    cells = ["entry","innings"]
    rows = []
    for field in ["leader","dominant"]:
        expected = pd.Series(index=b.index, dtype=float)
        for train,test in KFold(5,shuffle=True,random_state=42).split(ids):
            ref = b[b[ID].isin(ids[train])].groupby(cells)[field].mean()
            part = b[b[ID].isin(ids[test])]
            expected.loc[part.index] = part.join(ref.rename("expected"),on=cells).expected
        if expected.isna().any():
            raise ValueError("No reference observations")
        folds = {player:i for i,(_,test) in enumerate(KFold(5,shuffle=True,random_state=42).split(ids))
                 for player in ids[test]}
        adjusted = rk.role_residuals(b[b[field].notna()], field, folds).reindex(b.index)
        for mode,values in [("raw",b[field]),("between_players",b[field]-expected),("within_players",adjusted)]:
            g = values.groupby([b[ID],b.entry.ge(2)]).agg(["mean","count"]).unstack()
            ok = g["count"].fillna(0).min(axis=1)>=10
            gap = g["mean"].loc[ok, True] - g["mean"].loc[ok, False]
            rows.append(dict(metric=field,method=mode,players=len(gap),late_minus_early=gap.mean(),
                             mean_abs_gap=gap.abs().mean(),se=gap.sem()))
    pd.DataFrame(rows).to_csv(out/"role_checks.csv",index=False)


def check_average(b, out):
    b = b.sort_values(["date","match_id"])
    group = b.groupby(ID)
    third = 3*group.cumcount()//group.runs.transform("size")
    rows = []
    for i in range(3):
        train, test = [b[mask].groupby(ID)[["runs","outs"]].sum() for mask in (third!=i,third==i)]
        pool = (train.runs.sum()-train.runs)/(train.outs.sum()-train.outs)
        for k in [0,10,20]:
            pred = (train.runs+k*pool)/(train.outs+k).replace(0,np.nan)
            error = (pred-test.runs/test.outs.replace(0,np.nan)).where((train.outs>=5)&(test.outs>=5))
            for label,mask in [("all",group.size()>0),("under60",group.size()<60),("60plus",group.size()>=60)]:
                e = error[mask].dropna()
                rows.append(dict(third=i,k=k,group=label,n=len(e),mae=e.abs().mean(),rmse=np.sqrt((e**2).mean())))
    pd.DataFrame(rows).to_csv(out/"average_checks.csv",index=False)


def targets(raw, cross, teams, old, cover, out):
    if raw.Month.ne("January").any() or raw.Rating.isna().any():
        raise ValueError("Review target month and missing values")
    pairs = ["Team","Player"]
    rows = raw.merge(cross,on=pairs,how="left",validate="many_to_one",indicator=True)
    if not rows._merge.eq("both").all():
        raise ValueError("Review new ICC aliases in icc_identities.csv")
    matches = rows[rows[ID].notna()].copy()
    valid = pd.MultiIndex.from_frame(matches[[ID,"team_check"]]).isin(teams)
    if not valid.all() or not matches[ID].map(old.batter).eq(matches.batter).all():
        raise ValueError("Reviewed ID, team or batting label changed")
    conflict = matches.groupby([ID,"Year"]).Rating.transform("nunique").gt(1)
    matches[conflict].to_csv(out/"icc_conflicts.csv",index=False)
    rows[rows[ID].isna()].groupby(pairs).size().rename("records").to_csv(out/"icc_unmapped.csv")
    def best(frame):
        return frame.sort_values(["Rating","Year"],ascending=[False,True]).drop_duplicates(ID).set_index(ID)
    result = best(matches[~conflict])[["Rating","Year","Month"]].join(
        best(matches).Rating.rename("inclusive"),how="outer")
    result["conflicting_rows"] = matches[conflict].groupby(ID).size().reindex(result.index,fill_value=0)
    # January is guaranteed to be inside only after the first observed year.
    clean = matches[~conflict]
    first = clean[ID].map(cover["first"].str[:4].astype(int))
    last = clean[ID].map(cover["last"].str[:4].astype(int))
    inside = (clean.Year>first) & (clean.Year<=last)
    result["overlap_years"] = clean[inside].groupby(ID).Rating.max()
    return result


def evaluate(old, new, ratings, out):
    from sklearn.dummy import DummyRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, r2_score
    from xgboost import XGBRegressor
    ids = ratings.Rating.dropna().sort_index().index
    y = ratings.loc[ids,"Rating"]
    predictions = pd.DataFrame({"rating":y})
    metrics, correlations = [], []
    for version, frame in [("baseline",old),("revised",new)]:
        for target in ["Rating","inclusive","overlap_years"]:
            series = ratings[target].dropna()
            for field in ["FINAL_SCORE","PPI","CFS","ENS","career_avg","career_runs"]:
                x = frame.loc[series.index,field]
                correlations.append(dict(version=version,target=target,field=field,n=len(x),
                    pearson=x.corr(series),spearman=x.corr(series,method="spearman")))
        for model,reg in [
                ("mean",DummyRegressor()),
                ("runs_average",LinearRegression()),
                ("linear",LinearRegression()),
                ("xgb",XGBRegressor(n_estimators=100,max_depth=4,learning_rate=.05,
                                    subsample=.8,colsample_bytree=.8,random_state=42,n_jobs=1))]:
            cols = ["career_runs","career_avg"] if model=="runs_average" else FEATURES
            X = frame.loc[ids,cols]
            name = version+"_"+model
            for i,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=42).split(ids)):
                reg.fit(X.iloc[tr],y.iloc[tr])
                pred = reg.predict(X.iloc[te]).astype(float)
                fitted = reg.predict(X.iloc[tr]).astype(float)
                predictions.loc[ids[te],"fold"] = i
                predictions.loc[ids[te],name] = pred
                metrics.append(dict(version=version,model=model,fold=i,n=len(te),
                    mae=mean_absolute_error(y.iloc[te],pred),r2=r2_score(y.iloc[te],pred),
                    train_mae=mean_absolute_error(y.iloc[tr],fitted),train_r2=r2_score(y.iloc[tr],fitted)))
            metrics.append(dict(version=version,model=model,fold="pooled",n=len(y),
                mae=mean_absolute_error(y,predictions[name]),r2=r2_score(y,predictions[name])))
            if version == "revised" and model == "xgb":
                # Separate full-sample research fit. Never use it for reported CV scores.
                reg.fit(X,y)
                reg.save_model(out/"icc_xgb.json")
    if predictions.isna().any().any():
        raise ValueError("Incomplete held-out predictions")
    for version in ["baseline","revised"]:
        predictions[version+"_xgb_minus_linear_abs_error"] = (
            (predictions[version+"_xgb"]-y).abs() - (predictions[version+"_linear"]-y).abs())
    predictions.to_csv(out/"icc_predictions.csv")
    pd.DataFrame(metrics).to_csv(out/"icc_metrics.csv",index=False)
    pd.DataFrame(correlations).to_csv(out/"icc_correlations.csv",index=False)


def build(root=rk.ROOT, out=None):
    data = root/"data/processed"
    state, review = data/"state", data/"ranking_review"
    out = out or data/"rankings"
    out.mkdir(exist_ok=True,parents=True)
    cols = KEY+[ID,"delivery","non_striker_id","batting_team","year","world_cup","is_legal",
                "runs_off_bat","wides","noballs","dismissed_id","second_dismissed_id","bowler_wickets",
                "wickets_before","legal_before","target","state_eligible","batting_team_won"]
    x = pd.read_parquet(state/"deliveries.parquet",columns=cols,filters=[("regulation","=",True)])
    e = pd.read_parquet(review/"events.parquet")
    z = x[x.state_eligible].merge(e,on=KEY+[ID,"delivery"],validate="one_to_one")
    if len(z)!=len(e) or len(z)!=x.state_eligible.sum():
        raise ValueError("Run scripts/ranking.py on the same data")
    m = read(state/"matches.csv").set_index("match_id")
    batting = read(state/"batting.csv").set_index(ID)
    names = batting.batter
    old = read(review/"master_player_features.csv").set_index(ID)
    a,t = rk.aggregate(x,z,m)
    if "innings" not in batting or not a.groupby(ID).size().sort_index().equals(batting.innings.sort_index()):
        raise ValueError("Batting appearances differ. Rebuild state and ranking tables first.")
    original,_ = rk.rank(a,t,names)
    pd.testing.assert_frame_equal(original[FEATURES+["PPI","CFS","ENS","FINAL_SCORE","FINAL_RANK"]],
                                  old[FEATURES+["PPI","CFS","ENS","FINAL_SCORE","FINAL_RANK"]])
    a = a.join(entries(x),on=KEY+[ID],validate="one_to_one")
    b = a[a[ID].isin(old.index)].merge(t,on=KEY,validate="many_to_one")
    b["date"] = b.match_id.map(m.match_date)
    cover = b.groupby(ID).agg(first=("date","min"),last=("date","max"),entry_known=("entry","count"))
    cover["zero_ball_innings"] = b.balls.eq(0).groupby(b[ID]).sum()
    cover["partner_only_not_out"] = (b.striker_events.eq(0) & b.outs.eq(0)).groupby(b[ID]).sum()
    teams = b.groupby([ID,"team"]).size().index
    check_roles(b,out)
    check_average(b,out)
    u = z[z.innings.eq(2)&z.legal_before.ge(180)&z.wides.eq(0)]
    pd.crosstab(u.target.ge(250),u.pre.between(.2,.8)).to_csv(out/"s2_coverage.csv")
    changed = contested(a,z,.20)
    extra = {"high_target":rk.rank(a,t,names,**OPTIONS)[0]}
    for lo in [.1,.3]:
        extra[f"lower_{int(100*lo)}"] = rk.rank(contested(a,z,lo),t,names,**OPTIONS)[0]
    for key,opts in [("raw_average",dict(average_prior=0)),("prior20",dict(average_prior=20)),
                     ("original_roles",dict(roles=False))]:
        extra[key] = rk.rank(changed,t,names,**{**OPTIONS,**opts})[0]
    del x,z,e
    rk.export(data,out,changed,t,OPTIONS,extra)
    new = read(out/"master_player_features.csv").set_index(ID)
    raw = data.parent/"raw/icc_rankings.csv"
    cross = Path(__file__).with_name("icc_identities.csv")
    ratings = targets(read(raw),read(cross),teams,old,cover,out)
    counts = [f"s{i}_innings" for i in range(1,5)]
    cover["missing_ppi_contexts"] = new[counts].eq(0).sum(axis=1)
    new[["batter","innings","imputed_run_share","wpa_innings",*counts]].join(cover).join(
        ratings).to_csv(out/"coverage.csv")
    evaluate(old,new,ratings,out)
    manifest = {str(p.relative_to(root) if p.is_relative_to(root) else p.name):
        hashlib.sha256(p.read_bytes()).hexdigest() for p in [
            state/"deliveries.parquet",state/"batting.csv",state/"matches.csv",
            review/"events.parquet",review/"master_player_features.csv",raw,cross,
            Path(rk.__file__).with_name("build_state.py"),Path(rk.__file__),Path(__file__)]}
    (out/"inputs.json").write_text(json.dumps(manifest,indent=2))
    return out


if __name__ == "__main__":
    build()
