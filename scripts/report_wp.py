"""Summarize saved evaluation predictions without fitting any models."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import roc_auc_score

MODELS = ("constant","logistic","logistic_iso","forest","forest_iso")
KEY = ["match_id","innings","delivery"]
DEFAULT = Path(__file__).resolve().parents[1]/"data/processed/wp_evaluation"


def measure(frame, split, segment, bins, pairs):
    y = frame.actual.to_numpy(dtype=float)
    groups, ids = pd.factorize(frame.match_id)
    size = np.bincount(groups)
    losses = {}
    for label in MODELS:
        p = frame[label].to_numpy(dtype=float)
        if not np.isfinite(p).all() or p.min()<0 or p.max()>1:
            raise ValueError("Invalid probabilities")
        square = (p-y)**2
        clipped = np.clip(p, 1e-15, 1-1e-15)
        log = -np.where(y==1,np.log(clipped),np.log1p(-clipped))
        by_match = np.bincount(groups,weights=square)/size
        losses[label] = by_match
        bin_id = np.minimum((p*10).astype(int),9)
        error = 0.
        for k in range(10):
            mask = bin_id==k
            if not mask.any():
                continue
            predicted, observed = p[mask].mean(), y[mask].mean()
            error += mask.mean()*abs(predicted-observed)
            bins.append(dict(split=split,segment=segment,model=label,bin_start=k/10,
                             rows=mask.sum(),matches=len(np.unique(groups[mask])),
                             predicted=predicted,observed=observed))
        yield dict(split=split,segment=segment,model=label,matches=len(ids),rows=len(y),
                   auc=roc_auc_score(y,p) if y.min()!=y.max() else np.nan,
                   brier=square.mean(),log_loss=log.mean(),ece10=error,
                   match_brier=by_match.mean(),match_log_loss=(np.bincount(groups,weights=log)/size).mean(),
                   exact_wrong=int(((p==0)&(y==1) | (p==1)&(y==0)).sum()))
    if segment=="all":
        for a,b in [("forest_iso","forest"),("logistic_iso","logistic"),
                    ("forest_iso","logistic_iso"),("forest","logistic"),("forest_iso","logistic")]:
            delta = losses[a]-losses[b]
            margin = t.ppf(.975,len(ids)-1)*delta.std(ddof=1)/np.sqrt(len(ids))
            pairs.append(dict(split=split,a=a,b=b,matches=len(ids),difference=delta.mean(),
                              lower=delta.mean()-margin,upper=delta.mean()+margin))


def report(path=DEFAULT):
    checks = pd.read_csv(path/"checks.csv")
    expected = ["2022","2019",*[f"group{k}" for k in range(5)],"random_control"]
    if checks.split.tolist()!=expected or checks.iloc[:-1].overlap.any():
        raise ValueError("Incomplete evaluation or match overlap")
    plan = pd.read_csv(path/"match_splits.csv", dtype={"match_id":str}).set_index("match_id")
    scores, bins, pairs = [], [], []
    def add(df, name, detail=False):
        if df.empty:
            return
        if df.duplicated(KEY).any():
            raise ValueError("Repeated evaluation delivery")
        scores.extend(measure(df,name,"all",bins,pairs))
        if detail:
            for inn, group in df.groupby("innings"):
                scores.extend(measure(group,name,f"innings{inn}",bins,pairs))
                for phase, rows in group.groupby(pd.cut(group.balls_bowled, [-1,60,240,300],
                                                       labels=["1-10","11-40","41-50"]),observed=True):
                    scores.extend(measure(rows,name,f"innings{inn}_overs{phase}",bins,pairs))
    recent = pd.read_parquet(path/"2022.parquet")
    if set(recent.match_id) != set(plan.index[plan["2022"].isin(["test","partial"])]):
        raise ValueError("Wrong chronological test matches")
    add(recent[recent.match_date.dt.year<2026],"2022-25",True)
    add(recent[recent.match_date.dt.year==2026],"partial_2026")
    add(pd.read_parquet(path/"2019.parquet"),"2019-21")
    folds = []
    for k in range(5):
        df = pd.read_parquet(path/f"group{k}.parquet")
        if set(df.match_id) != set(plan.index[plan.fold==k]):
            raise ValueError("Wrong matches in test fold")
        folds.append(df)
        add(df,f"group{k}")
    grouped = pd.concat(folds,ignore_index=True)
    if grouped.match_id.nunique() != len(plan):
        raise ValueError("Incomplete grouped evaluation")
    add(grouped,"grouped",True)
    add(pd.read_parquet(path/"random_control.parquet"),"random_control")
    for data, filename in [(scores,"metrics"),(bins,"reliability"),(pairs,"paired_brier")]:
        pd.DataFrame(data).to_csv(path/f"{filename}.csv",index=False)
    return pd.DataFrame(scores)


if __name__ == "__main__":
    print(report().query("segment == 'all'").round(5).to_string(index=False))
