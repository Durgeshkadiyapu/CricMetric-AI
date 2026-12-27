"""Observed innings, eligible opportunities and delivery boundaries."""
import unittest
import numpy as np
import pandas as pd

from scripts import ranking as rk
from scripts.build_state import batting_totals, read_match, prepare
from scripts.evaluate_rankings import contested, entries, read

DATA = rk.ROOT/"data/processed"


def sample():
    x = pd.DataFrame(dict(
        match_id="m", innings=2, delivery=range(1,6), regulation=True, year=2025,
        batting_team="A", world_cup=True, batting_team_won=True, runs_off_bat=[1,0,0,0,4],
        batter_id=list("AABBB"), non_striker_id=list("BACDE"),
        dismissed_id=["","A","C","D",""], second_dismissed_id=["","","T","",""],
        wicket_type=["","caught","run out, timed out","run out",""],
        player_dismissed=["","A","C, T","D",""], bowler_wickets=[0,1,0,0,0],
        wickets_on_ball=[0,1,2,1,0], wickets_before=[3,3,4,6,7],
        legal_before=range(290,295), wides=0, noballs=0, is_legal=True,
        ball_faced=True, target=275, pre=.5, post=.5, credited=True, wpa=0.))
    x["batter"],x["non_striker"] = x.batter_id,x.non_striker_id
    teams = pd.DataFrame(dict(team1=["A"],team2=["B"]),index=["m"])
    a,_ = rk.aggregate(x,x,teams)
    return x, contested(a,x,.2).set_index("batter_id")


class Participation(unittest.TestCase):
    def test_non_striker_finish_does_not_invent_events(self):
        x,a = sample()
        self.assertTrue(a.index.is_unique)
        self.assertEqual(set(a.index),set("ABCDET"))
        self.assertEqual(a.loc["E",["runs","balls","outs","share","striker_events"]].tolist(),[0]*5)
        self.assertTrue(a.loc["E",["b1","b2","b4","wpa","credited"]].isna().all())
        self.assertEqual(a.at["B","share"],1)
        self.assertEqual(a.at["B","b2"],3)
        b = batting_totals(x).set_index("batter_id")
        self.assertEqual(b.loc["E","innings"],1)
        self.assertTrue(pd.isna(b.at["E","average"]))

    def test_run_out_and_unseen_timed_out(self):
        x,a = sample()
        b = batting_totals(x).set_index("batter_id")
        for pid in ["C","T","D"]:
            self.assertEqual(a.loc[pid,["balls","outs"]].tolist(),[0,1])
            self.assertEqual(b.at[pid,"average"],0.)
            self.assertEqual(b.at[pid,"innings"],1)
        self.assertNotIn(("m",2,"T"),entries(x).index)
        self.assertEqual(b.at["T","batter"],"T")

    def test_timed_out_match(self):
        meta,rows = read_match(rk.ROOT/"data/raw/odis/1384429.csv",set())
        x = prepare(rows,pd.DataFrame([meta]))
        batter = batting_totals(x).set_index("batter_id").loc["896d78ad"]
        self.assertEqual((batter.innings,batter.balls,batter.dismissals),(1,0,1))

    def test_repeat_partner_and_wide(self):
        x,_ = sample()
        x = x.iloc[:2].copy()
        x.loc[0,["wides","runs_off_bat"]] = [1,0]
        x.loc[0,["is_legal","ball_faced"]] = False
        b = batting_totals(x).set_index("batter_id")
        self.assertEqual((b.at["A","innings"],b.at["A","balls"]),(1,1))
        self.assertEqual((b.at["B","innings"],b.at["B","balls"]),(1,0))
        x["regulation"] = False
        y,_ = sample()
        z = batting_totals(pd.concat([y,x.assign(innings=3)],ignore_index=True))
        pd.testing.assert_frame_equal(z,batting_totals(y))

    def test_last_over_uses_pre_delivery_count(self):
        x = pd.DataFrame(dict(innings=[2,2,2,2,2,1], legal_before=[293,294,294,299,300,294]))
        self.assertEqual(rk.last_over(x).index.tolist(),[1,2,3])


class Snapshot(unittest.TestCase):
    def test_opportunities_and_coverage(self):
        s = read(DATA/"rankings/master_player_features.csv").set_index("batter_id")
        c = read(DATA/"rankings/coverage.csv").set_index("batter_id").loc[s.index]
        b = read(DATA/"state/batting.csv").set_index("batter_id").loc[s.index]
        np.testing.assert_array_equal(s.innings,b.innings)
        np.testing.assert_array_equal(c.innings,s.innings)
        self.assertTrue((c.partner_only_not_out<=c.zero_ball_innings).all())
        self.assertEqual(c.partner_only_not_out.sum(),90)
        self.assertEqual(c.partner_only_not_out.gt(0).sum(),55)
        self.assertTrue((c.entry_known<=c.innings).all())
        cols = [f"s{i}_innings" for i in range(1,5)]
        np.testing.assert_array_equal(s[cols].eq(0).sum(axis=1),c.missing_ppi_contexts)
        self.assertEqual(c.missing_ppi_contexts.eq(4).sum(),5)
        keys = ["match_id","innings","delivery","batter_id"]
        x = pd.read_parquet(DATA/"state/deliveries.parquet",filters=[("regulation","=",True)],
            columns=keys+["non_striker_id","dismissed_id","second_dismissed_id","world_cup",
                          "wides","legal_before"])
        wc = x[x.world_cup]
        pairs = pd.concat([wc[["match_id",key]].set_axis(["match_id","id"],axis=1)
            for key in ["batter_id","non_striker_id","dismissed_id","second_dismissed_id"]])
        n = pairs.groupby("id").match_id.nunique()
        np.testing.assert_array_equal(s.s3_innings,n.reindex(s.index,fill_value=0))
        e = pd.read_parquet(DATA/"ranking_review/events.parquet")
        sub = x.merge(e,on=keys,validate="one_to_one")
        n = sub[sub.innings.eq(2)&sub.legal_before.ge(180)&sub.wides.eq(0)&sub.pre.between(.2,.8)]
        np.testing.assert_array_equal(s.s2_innings,n.groupby("batter_id").match_id.nunique().reindex(s.index,fill_value=0))
        observed = sub[sub.credited].groupby("batter_id").match_id.nunique()
        np.testing.assert_array_equal(s.wpa_innings,observed.loc[s.index])
