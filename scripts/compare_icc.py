"""Retrospective player-label benchmarks. Frozen inputs, no hyperparameter search."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

if __package__:
    from .evaluate_rankings import FEATURES, read
else:
    from evaluate_rankings import FEATURES, read


def sample(players, research):
    labels = read(research/"icc_predictions.csv").set_index("batter_id").sort_index()
    x = players.set_index("batter_id").loc[labels.index]
    if not labels.index.is_unique or not x.index.is_unique:
        raise ValueError("Duplicate player ID")
    if not np.isfinite(labels.rating).all():
        raise ValueError("Missing ICC target")
    return x, labels


def ridge_model():
    return make_pipeline(StandardScaler(), Ridge(alpha=1))


def dashboard_fit(players, research):
    x, labels = sample(players, research)
    x = x[FEATURES]
    y = labels.rating
    model = ridge_model()
    preds = pd.Series(index=x.index,dtype=float)
    for fold,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=42).split(x)):
        np.testing.assert_array_equal(labels.fold.iloc[te],fold)
        model.fit(x.iloc[tr],y.iloc[tr])
        preds.iloc[te] = model.predict(x.iloc[te])
    # Refit for display only. Express standardized slopes in original score units.
    model.fit(x,y)
    scaler, reg = model.steps[0][1], model.steps[1][1]
    coef = reg.coef_/scaler.scale_
    base = float(reg.intercept_)
    np.testing.assert_allclose(base+(players[FEATURES]-scaler.mean_)@coef,
                               model.predict(players[FEATURES]),atol=1e-9,rtol=0)
    return dict(ids=x.index.tolist(),mean=scaler.mean_.tolist(),coef=coef.tolist(),
                base=base,mae=float(mean_absolute_error(y,preds)),r2=float(r2_score(y,preds)))


def compare(research, out):
    x, labels = sample(read(research/"master_player_features.csv"), research)
    y = labels.rating
    models = dict(mean=DummyRegressor(), runs_average=LinearRegression(),
        linear=LinearRegression(), ridge=ridge_model(),
        forest=RandomForestRegressor(n_estimators=100,random_state=42,n_jobs=1),
        xgb=XGBRegressor(n_estimators=100,max_depth=4,learning_rate=.05,
                         subsample=.8,colsample_bytree=.8,random_state=42,n_jobs=1))
    rows = []
    for seed in range(42,52):
        preds = pd.DataFrame(index=x.index)
        for fold,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=seed).split(x)):
            if seed==42:
                np.testing.assert_array_equal(labels.fold.iloc[te],fold)
            for name,model in models.items():
                features = ["career_runs","career_avg"] if name=="runs_average" else FEATURES
                a = x[features]
                model.fit(a.iloc[tr],y.iloc[tr])
                pred = model.predict(a.iloc[te]).astype(float)
                preds.loc[x.index[te],name] = pred
                rows.append(dict(seed=seed,fold=fold,model=name,n=len(te),
                    train_mae=mean_absolute_error(y.iloc[tr],model.predict(a.iloc[tr])),
                    mae=mean_absolute_error(y.iloc[te],pred),r2=r2_score(y.iloc[te],pred)))
        for name,pred in preds.items():
            if seed==42 and "revised_"+name in labels:
                np.testing.assert_allclose(pred,labels["revised_"+name],rtol=0,atol=1e-5)
            rows.append(dict(seed=seed,fold="pooled",model=name,n=len(y),
                mae=mean_absolute_error(y,pred),rmse=np.sqrt(np.mean((y-pred)**2)),
                r2=r2_score(y,pred),bias=(pred-y).mean()))
    out.parent.mkdir(exist_ok=True,parents=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out,index=False)
    print(frame[frame.fold=="pooled"].groupby("model")[["mae","rmse","r2","bias"]].mean())


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    compare(Path(__file__).resolve().parents[1]/"data/processed/rankings", parser.parse_args().output)
