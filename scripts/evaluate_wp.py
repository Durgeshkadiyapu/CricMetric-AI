"""Phase 3. Evaluate post-delivery win probability on the corrected ODI table."""
from pathlib import Path
import hashlib
import json
import platform
import time

from threadpoolctl import threadpool_limits
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
FEATURES = ["innings", "over_num", "cumulative_runs", "cumulative_wickets",
            "wickets_remaining", "balls_remaining", "runs_remaining", "rrr", "current_rr"]
KEY = ["match_id", "innings", "delivery"]
RF = dict(n_estimators=200, max_depth=16, min_samples_split=10, min_samples_leaf=1,
          max_features="log2", random_state=SEED, n_jobs=4)


def load(path):
    cols = KEY + ["match_date", "over_num", "cumulative_runs", "cumulative_wickets",
                  "balls_remaining", "runs_remaining", "balls_bowled", "state_eligible",
                  "batting_team_won", "innings_end"]
    x = pd.read_parquet(path, columns=cols, filters=[("state_eligible", "=", True)])
    # The final delivery of the chase reveals the answer. Innings one is still live.
    x = x.loc[~(x.innings.eq(2) & x.innings_end)].reset_index(drop=True)
    if (x.duplicated(KEY).any() or x.batting_team_won.isna().any()
            or x.match_date.isna().any() or not x.state_eligible.all()
            or not x.innings.isin([1, 2]).all() or x.balls_remaining.isna().any()
            or x.loc[x.innings.eq(2), "runs_remaining"].isna().any()):
        raise ValueError("Incomplete or invalid evaluation states")
    return x


def features(x):
    f = x[["innings", "over_num", "cumulative_runs", "cumulative_wickets",
           "balls_remaining"]].copy()
    f["wickets_remaining"] = 10 - x.cumulative_wickets
    f["runs_remaining"] = x.runs_remaining.where(x.innings.eq(2), 0)
    f["rrr"] = f.runs_remaining * 6 / x.balls_remaining.clip(lower=1)
    f["current_rr"] = x.cumulative_runs * 6 / x.balls_bowled.clip(lower=1)
    return f[FEATURES].astype("float32")


def partition(x):
    dates = x[["match_id","match_date"]].drop_duplicates().sort_values("match_id")
    if dates.match_id.duplicated().any():
        raise ValueError("Match crosses date groups")
    dates = dates.set_index("match_id")
    fold = np.empty(len(dates), dtype=int)
    for k, (_, test) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(dates)):
        fold[test] = k
    dates["fold"] = fold
    years = dates.match_date.dt.year
    for start in (2019, 2022):
        dates[str(start)] = np.select(
            [years < start-3, years < start, years < (2022 if start == 2019 else 2026),
             (years == 2026) & (start == 2022)],
            ["fit", "calibrate", "test", "partial"], default="unused")
    return dates


def splits(x, plan):
    for start in ("2022", "2019"):
        role = x.match_id.map(plan[start]).to_numpy()
        yield start, *(np.flatnonzero(role == key) for key in ("fit","calibrate","test","partial"))
    folds = x.match_id.map(plan.fold).to_numpy()
    for k in range(5):
        cal = (k+1) % 5
        yield (f"group{k}", np.flatnonzero((folds != k) & (folds != cal)),
               np.flatnonzero(folds == cal), np.flatnonzero(folds == k), np.array([], dtype=int))
    # Negative control only. Never export delivery-random predictions for player attribution.
    dev, test = train_test_split(np.arange(len(x)), test_size=.2, random_state=SEED)
    tr, ca = train_test_split(dev, test_size=.25, random_state=SEED)
    yield "random_control", tr, ca, test, np.array([], dtype=int)


def validate(x, name, tr, ca, te, partial):
    ids = x.match_id.to_numpy()
    sets = [set(ids[ix]) for ix in (tr, ca, te, partial)]
    if not all(sets[:3]):
        raise ValueError("Empty partition")
    overlap = set().union(*(a & b for i,a in enumerate(sets) for b in sets[:i]))
    if name != "random_control" and overlap:
        raise ValueError("Match overlap")
    if name.isdigit():
        dates = x.match_date.to_numpy()
        if not (dates[tr].max() < dates[ca].min() <= dates[ca].max() < dates[te].min()
                and (not len(partial) or dates[te].max() < dates[partial].min())):
            raise ValueError("Time overlap")
    return dict(split=name, overlap=len(overlap), **{
        key: len(group) for key,group in zip(["fit","calibrate","test","partial"], sets)})


def fit_probabilities(model, X, y, tr):
    # BLAS reduction order changes the float32 logistic fit. Average tree
    # predictions serially so the worker completion order cannot affect ties.
    with threadpool_limits(limits=1, user_api="blas"):
        model.fit(X.iloc[tr], y[tr])
        if isinstance(model, RandomForestClassifier):
            model.set_params(n_jobs=1)
        return model.predict_proba(X)[:,1]


def run(root=ROOT, out=None):
    path = root/"data/processed/state/deliveries.parquet"
    out = out or root/"data/processed/wp_evaluation"
    out.mkdir(exist_ok=True, parents=True)
    x = load(path)
    plan = partition(x)
    plan.to_csv(out/"match_splits.csv")
    cfg = dict(input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), seed=SEED,
               python=platform.python_version(), pandas=pd.__version__, sklearn=sklearn.__version__,
               numpy=np.__version__, features=FEATURES, forest=RF,
               blas_threads=1, forest_prediction_jobs=1)
    (out/"run.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
    X = features(x)
    y = x.batting_team_won.to_numpy(dtype=int)
    checks, comparison = [], []
    for name, tr, ca, te, partial in splits(x,plan):
        start = time.monotonic()
        checks.append(validate(x,name,tr,ca,te,partial))
        print(checks[-1], flush=True)
        ev = np.concatenate([te, partial])
        result = x.iloc[ev][KEY+["match_date","balls_bowled"]].copy()
        result["actual"] = y[ev]
        result["constant"] = y[tr].mean()
        models = {}
        for label, model in [
            ("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED))),
            ("forest", RandomForestClassifier(**RF))]:
            raw = fit_probabilities(model, X, y, tr)
            iso = IsotonicRegression(out_of_bounds="clip").fit(raw[ca], y[ca])
            result[label] = raw[ev]
            result[label+"_iso"] = iso.predict(raw[ev])
            checks[-1][label+"_fit_brier"] = np.mean((raw[tr]-y[tr])**2)
            if name == "2022":
                models[label] = (model,iso)
                for tag, pred in [(label,raw), (label+"_iso",iso.predict(raw))]:
                    for sample, ix in [("train", tr), ("2022-25", te)]:
                        z = pred[ix].astype(float)
                        comparison.append(dict(
                            sample=sample, model=tag, rows=len(ix), auc=roc_auc_score(y[ix],z),
                            brier=brier_score_loss(y[ix],z),
                            log_loss=log_loss(y[ix],np.clip(z,1e-15,1-1e-15)),
                            wrong_zero=((z==0)&(y[ix]==1)).sum(),
                            wrong_one=((z==1)&(y[ix]==0)).sum()))
                del pred
            del model, iso, raw
        if name == "2022":
            pd.DataFrame(comparison).to_csv(out/"train_test.csv",index=False)
            joblib.dump(models, out/"temporal_models.joblib")
        del models
        result.to_parquet(out/f"{name}.parquet", index=False)
        pd.DataFrame(checks).to_csv(out/"checks.csv",index=False)
        print(name, round(time.monotonic()-start,1), "seconds", flush=True)


if __name__ == "__main__":
    run()
