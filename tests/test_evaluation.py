"""Offline regression tests for ranking evaluation."""
import unittest

import numpy as np
import pandas as pd

from scripts import evaluate_rankings as p
from scripts import ranking as rk

DATA = rk.ROOT/"data/processed"
OUT = DATA/"rankings"
ID = rk.ID


class Rules(unittest.TestCase):
    def test_crossing_boundaries(self):
        a = pd.DataFrame(dict(match_id=["x"], innings=[2], batter_id=["a"], r2=[30], b2=[10]))
        z = pd.DataFrame(dict(match_id="x",innings=[2]*6+[1], batter_id="a",
            legal_before=[179,180,190,220,256,270,280], wides=[0,0,0,0,0,1,0],
            pre=[.5,.20,.80,.19,.81,.4,.5], runs_off_bat=[6,1,2,4,6,0,4]))
        v = p.contested(a,z,.2)
        self.assertEqual((v.r2.item(),v.b2.item()),(3,2))

    def test_entries_include_non_striker(self):
        x = pd.DataFrame(dict(match_id="x",innings=1,delivery=[1,2,3,4],
            batter_id=["a","c","d","e"],non_striker_id=["b"]*4))
        self.assertEqual(p.entries(x).to_list(),[0,0,1,1,2])

    def test_other_players_set_reference(self):
        x = pd.DataFrame(dict(batter_id=list("aabbcc"),entry=[0,2]*3,innings=1,
                              value=[.9,.4,.6,.4,.4,.2]))
        resid = rk.role_residuals(x,"value")
        np.testing.assert_allclose(resid.iloc[:2],[.4,.1],atol=1e-9)
        x.loc[0,"value"] = 0.
        self.assertAlmostEqual(rk.role_residuals(x,"value").iloc[1],resid.iloc[1])

    def test_no_alias_collisions(self):
        m = p.read(rk.ROOT/"scripts/icc_identities.csv")
        self.assertFalse(m.duplicated(["Team","Player"]).any())
        self.assertEqual(m.set_index("Player").loc["Darren BRAVO","batter"],"DM Bravo")
        self.assertEqual(m.set_index("Player").loc["Ricardo POWELL","batter"],"RL Powell")
        self.assertTrue(m[m.Player.eq("Saeed ANWAR")][ID].isna().all())


@unittest.skipUnless((OUT/"inputs.json").exists(),"Run scripts/evaluate_rankings.py first")
class Snapshot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.new = p.read(OUT/"master_player_features.csv").set_index(ID)
        cls.old = p.read(DATA/"ranking_review/master_player_features.csv").set_index(ID).loc[cls.new.index]

    def test_same_cohort_and_unchanged_statistics(self):
        s = self.new
        self.assertTrue(s.index.is_unique)
        self.assertEqual(len(s),474)
        cols = ["career_runs","career_avg","innings","balls","dismissals","total_wpa","top_credit",
                "s1_score","s3_score","s4_score","c1_score","volume_norm","c2_excess"]
        pd.testing.assert_frame_equal(s[cols],self.old[cols])
        pool = s.career_runs.sum()/s.dismissals.sum()
        np.testing.assert_allclose(s.smoothed_avg,(s.career_runs+10*pool)/(s.dismissals+10))

    def test_score_and_scenarios(self):
        s = self.new
        for key,v in dict(PPI=.25*s.s1_score+.30*s.s2_score+.25*s.s3_score+.20*s.s4_score,
                          CFS=.40*s.c1_score+.35*s.c2_score+.25*s.c3_score,
                          ENS=.35*s.era_adj_avg_norm+.30*s.volume_norm+.35*s.opp_quality_norm,
                          FINAL_SCORE=.35*s.PPI+.35*s.CFS+.30*s.ENS).items():
            np.testing.assert_allclose(v,s[key],atol=.005001)
        self.assertTrue(s.FINAL_SCORE.rank(method="min",ascending=False).eq(s.FINAL_RANK).all())
        ranks = p.read(OUT/"scenario_ranks.csv").set_index(ID).loc[s.index]
        np.testing.assert_array_equal(ranks.weights_35_35_30,s.FINAL_RANK)
        np.testing.assert_array_equal(ranks.baseline,self.old.FINAL_RANK)
        self.assertEqual(ranks.filter(regex="^omit_").shape[1],31)
        for label,row in p.read(OUT/"stability.csv").set_index("scenario").iterrows():
            alt = ranks[label]
            self.assertEqual(row.top10,((alt<=10)&(s.FINAL_RANK<=10)).sum())
            self.assertAlmostEqual(row.rho,alt.corr(s.FINAL_RANK,method="spearman"))

    def test_held_out_errors_and_target(self):
        from sklearn.metrics import r2_score
        from xgboost import XGBRegressor
        pred = p.read(OUT/"icc_predictions.csv").set_index(ID)
        coverage = p.read(OUT/"coverage.csv").set_index(ID)
        self.assertTrue(pred.index.is_unique)
        self.assertEqual(set(pred.index),set(coverage.Rating.dropna().index))
        self.assertFalse(coverage.loc[coverage.batter.isin(["DJ Bravo","R Powell","RD Shah","Shaiman Anwar"]),"Rating"].notna().any())
        conflicts = p.read(OUT/"icc_conflicts.csv")
        self.assertTrue(coverage.reset_index().merge(conflicts,on=[ID,"Year"]).empty)
        for row in p.read(OUT/"icc_metrics.csv").query("fold=='pooled'").itertuples():
            yhat = pred[row.version+"_"+row.model]
            self.assertAlmostEqual(row.mae,(yhat-pred.rating).abs().mean())
            self.assertAlmostEqual(row.r2,r2_score(pred.rating,yhat))
        model = XGBRegressor()
        model.load_model(OUT/"icc_xgb.json")
        self.assertEqual(model.get_booster().feature_names,p.FEATURES)
        self.assertTrue(np.isfinite(model.predict(self.new[p.FEATURES])).all())
