"""Regression checks for the win-probability evaluation, including repeatability across thread settings."""
import unittest
import numpy as np
import pandas as pd

from scripts.evaluate_wp import ROOT, FEATURES, features, load, partition, splits, validate
from scripts.report_wp import MODELS, measure


class WinProbabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load(ROOT/"data/processed/state/deliveries.parquet")
        cls.plan = partition(cls.data)

    def test_prediction_repeatability(self):
        from threadpoolctl import threadpool_limits
        from scripts.evaluate_wp import fit_probabilities
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.ensemble import RandomForestClassifier
        sample = self.data.iloc[::100].reset_index(drop=True)
        X = features(sample)
        y = sample.batting_team_won.to_numpy(dtype=int)
        fit = np.arange(len(y)//2)
        def predict(threads):
            with threadpool_limits(limits=threads, user_api="blas"):
                logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
                forest = RandomForestClassifier(n_estimators=15, max_depth=7, n_jobs=2, random_state=42)
                return [fit_probabilities(model, X, y, fit) for model in (logistic,forest)]
        left, right = predict(1), predict(3)
        np.testing.assert_array_equal(left, right)

    def test_population(self):
        x = self.data
        self.assertTrue(x.state_eligible.all())
        self.assertFalse((x.innings.eq(2) & x.innings_end).any())
        self.assertTrue(x.loc[x.innings.eq(2),"runs_remaining"].gt(0).all())
        self.assertTrue(x.loc[x.innings.eq(1),"runs_remaining"].isna().all())
        self.assertTrue(np.isfinite(features(x)).all().all())

    def test_partition_isolation_and_group_coverage(self):
        counts = np.zeros(len(self.data),dtype=int)
        for name, tr, ca, te, extra in splits(self.data,self.plan):
            check = validate(self.data,name,tr,ca,te,extra)
            if name == "random_control":
                self.assertGreater(check["overlap"],0)
                self.assertEqual(len(np.unique(np.r_[tr,ca,te])),len(counts))
                continue
            self.assertEqual(check["overlap"],0)
            if name.startswith("group"):
                counts[te] += 1
            if name == "2022":
                dates = self.data.match_date.dt.year
                self.assertTrue(dates.iloc[tr].lt(2019).all())
                self.assertTrue(dates.iloc[ca].between(2019,2021).all())
                self.assertTrue(dates.iloc[te].between(2022,2025).all())
                self.assertTrue(dates.iloc[extra].eq(2026).all())
        self.assertTrue((counts==1).all())

    def test_invalid_splits_fail(self):
        x = self.data
        a,b,c = [np.array([i]) for i in x.sort_values("match_date").drop_duplicates("match_date").index[:3]]
        empty = np.array([],dtype=int)
        with self.assertRaisesRegex(ValueError,"Match overlap"):
            validate(x,"group0",a,b,a,empty)
        with self.assertRaisesRegex(ValueError,"Time overlap"):
            validate(x,"2022",c,b,a,empty)

    def test_only_known_features(self):
        x = self.data.iloc[:10].copy()
        x["innings"] = 2
        x["balls_bowled"],x["balls_remaining"] = 288,12
        x["cumulative_runs"],x["runs_remaining"] = 295,5
        before = features(x)
        self.assertAlmostEqual(float(before.current_rr.iloc[0]),295/48,places=5)
        self.assertEqual(before.rrr.iloc[0],2.5)
        self.assertEqual(list(before),FEATURES)
        x["match_id"],x["batting_team_won"],x["innings_end"] = "unknown",False,True
        pd.testing.assert_frame_equal(before,features(x))
        x["innings"] = 1
        self.assertTrue(features(x)[["rrr","runs_remaining"]].eq(0).all().all())

    def test_equal_match_weighting(self):
        x = pd.DataFrame(dict(match_id=["a","a","b"],actual=[0,0,1]))
        for label in MODELS:
            x[label] = 0.
        result = next(measure(x,"toy","all",[],[]))
        self.assertAlmostEqual(result["brier"],1/3)
        self.assertAlmostEqual(result["match_brier"],.5)
        self.assertEqual(result["exact_wrong"],1)
        self.assertTrue(np.isfinite(result["log_loss"]))
