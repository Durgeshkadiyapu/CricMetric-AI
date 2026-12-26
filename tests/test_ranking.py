"""ODI ranking tests. Full snapshot checks run after the ranking review is built."""
import unittest

import numpy as np
import pandas as pd

from scripts.ranking import ROOT, ID, KEY, attribute, rank, aggregate, norm

DATA = ROOT/"data/processed"
OUT = DATA/"ranking_review"


class Attribution(unittest.TestCase):
    def test_first_ball_partner_and_extras(self):
        x = pd.DataFrame(dict(match_id=["m"]*5, innings=[2]*5, delivery=[1,2,3,4,5],
            batter_id=list("ABBAA"),post=[.3,.51,.52,.55,.7],start=[.4]+[np.nan]*4,
            innings_end=[False]*4+[True],batting_team_won=[1]*5,
            wicket_type=["","", "run out","",""],bowler_wickets=[0]*5,
            dismissed_id=["","","C","",""],wickets_on_ball=[0,0,1,0,0],
            extras=[0,0,0,1,0],is_legal=[True,True,True,False,True]))
        # A distinct first innings keeps the model reset separate.
        first = x.iloc[:1].assign(innings=1,post=.55,start=.5,innings_end=True)
        x = pd.concat([first,x],ignore_index=True)
        ledger = attribute(x)
        np.testing.assert_allclose(x.wpa,[.05,-.1,.21,0,0,.45])
        self.assertAlmostEqual(ledger.loc[("m",2),"team"],.04)
        self.assertAlmostEqual(ledger.loc[("m",2),"reset_to_chase"],-.05)

    def test_no_scale_variation(self):
        self.assertEqual(norm(pd.Series([2,2])).tolist(),[50.,50.])


@unittest.skipUnless((OUT/"stability.csv").exists(),"Build the Phase 4 review first")
class RankingSnapshot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = pd.read_csv(OUT/"master_player_features.csv",dtype={ID:str}).set_index(ID)
        cls.e = pd.read_parquet(OUT/"events.parquet")

    def test_event_coverage_and_credit(self):
        keys = KEY+["delivery", ID]
        cols = keys+["innings_end","batting_team_won","wicket_type","wickets_on_ball",
                     "extras","runs_off_bat","dismissed_id","bowler_wickets"]
        raw = pd.read_parquet(DATA/"state/deliveries.parquet",columns=cols,
                              filters=[("state_eligible","=",True)])
        e = self.e
        pd.testing.assert_frame_equal(raw[keys].reset_index(drop=True),e[keys].reset_index(drop=True))
        x = raw.merge(e,on=keys,validate="one_to_one")
        end = x.innings.eq(2)&x.innings_end
        self.assertTrue(x.loc[end,"post"].eq(x.loc[end,"batting_team_won"].astype(float)).all())
        no_credit = x.extras.gt(0)|x.wicket_type.isin(["run out","retired hurt"])|x.wickets_on_ball.gt(1)
        self.assertTrue(x.loc[no_credit,"wpa"].eq(0).all())
        self.assertTrue(x.loc[x.credited & x.wickets_on_ball.gt(0),"dismissed_id"].eq(
            x.loc[x.credited & x.wickets_on_ball.gt(0),ID]).all())
        dots = x.credited & x.runs_off_bat.eq(0) & x.wickets_on_ball.eq(0)
        self.assertTrue(x.loc[dots,"wpa"].le(1e-12).all())
        first = x.credited & x.delivery.eq(1) & x.bowler_wickets.eq(1)
        self.assertTrue(first.any() and x.loc[first,"wpa"].lt(0).all())

    def test_conservation(self):
        e = self.e
        np.testing.assert_allclose(e.post-e.pre,e.wpa+e.residual,atol=1e-12)
        previous = e.groupby(KEY).post.shift()
        mask = e.delivery.gt(1)
        np.testing.assert_allclose(e.pre[mask],previous[mask],atol=1e-12)
        ledger = pd.read_csv(OUT/"reconciliation.csv")
        np.testing.assert_allclose(ledger.players+ledger.team,ledger.closing-ledger.opening,atol=1e-10)
        np.testing.assert_allclose(self.s.total_wpa,e.groupby(ID).wpa.sum().reindex(self.s.index),atol=1e-10)

    def test_batting_and_pillars(self):
        s = self.s
        all_bat = pd.read_csv(DATA/"state/batting.csv",dtype={ID:str}).set_index(ID)
        cutoff = int(all_bat.balls[all_bat.balls.gt(0)].quantile(.75))
        self.assertEqual(set(s.index),set(all_bat.index[all_bat.balls.ge(cutoff)]))
        np.testing.assert_allclose(s.career_avg,all_bat.loc[s.index,"average"])
        np.testing.assert_allclose(s.career_runs,all_bat.loc[s.index,"runs"])
        for k,v in {"PPI":.25*s.s1_score+.30*s.s2_score+.25*s.s3_score+.20*s.s4_score,
                    "CFS":.4*s.c1_score+.35*s.c2_score+.25*s.c3_score,
                    "ENS":.35*s.era_adj_avg_norm+.30*s.volume_norm+.35*s.opp_quality_norm,
                    "FINAL_SCORE":.35*s.PPI+.35*s.CFS+.30*s.ENS}.items():
            np.testing.assert_allclose(s[k],v,atol=.005001)
            if k!="FINAL_SCORE":
                component = pd.read_csv(OUT/f"{k.lower()}_scores.csv",dtype={ID:str}).set_index(ID)
                np.testing.assert_allclose(s[k],component.loc[s.index,k])
        self.assertTrue(s.FINAL_RANK.eq(s.FINAL_SCORE.rank(method="min",ascending=False)).all())
        self.assertTrue(s.loc[s.s3_innings.eq(0),"s3_score"].gt(0).all())

    def test_situations(self):
        x = pd.read_parquet(DATA/"state/deliveries.parquet",filters=[("regulation","=",True)],
            columns=KEY+[ID,"target","wickets_before","legal_before","wides","batting_team_won"])
        x = x[x.wides.eq(0)]
        for col, mask in [
            ("s1_innings",x.innings.eq(1)&x.wickets_before.ge(3)&x.legal_before.lt(120)),
            ("s2_innings",x.innings.eq(2)&x.target.ge(250)&x.legal_before.ge(180)),
            ("s4_innings",x.innings.eq(2)&x.batting_team_won.eq(True)&x.wickets_before.ge(3)&x.legal_before.lt(150))]:
            n = x[mask].groupby(ID).match_id.nunique()
            np.testing.assert_allclose(self.s[col],n.reindex(self.s.index,fill_value=0))

    def test_similarity_and_sensitivity(self):
        sim = pd.read_csv(OUT/"player_similarity.csv",dtype={ID:str,"similar_id":str})
        self.assertFalse(sim.batter_id.eq(sim.similar_id).any())
        self.assertEqual(len(sim),len(self.s)*5)
        self.assertTrue(sim.groupby(ID).similar_id.nunique().eq(5).all())
        stats = pd.read_csv(OUT/"stability.csv").set_index("scenario")
        self.assertEqual(stats.loc["weights_35_35_30","max_move"],0)
        self.assertEqual(stats.index.str.startswith("weights_").sum(),19)
