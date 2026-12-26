"""Offline scorekeeping regressions using the local Cricsheet snapshot."""
import unittest
import csv
from collections import Counter
import pandas as pd
from scripts.build_state import ROOT, over_balls, prepare, read_match


def load(mid):
    return read_match(ROOT/"data/raw/odis"/f"{mid}.csv", set())


class MatchTests(unittest.TestCase):
    def test_revised_chase(self):
        meta, rows = load(1022359)
        self.assertEqual((meta["match_winner"], meta["target_runs"], meta["target_balls"]),
                         ("Pakistan", 101, 162))
        df = prepare(rows, pd.DataFrame([meta]))
        self.assertFalse(df.state_eligible.any())
        self.assertTrue(df.target.isna().all())
        self.assertTrue(df.loc[df.innings.eq(2), "batting_team_won"].all())
        self.assertEqual(over_balls("26.1"), 157)

    def test_penalties(self):
        for mid, expected in [(1420222, (0,5,234)), (1486776, (10,0,220))]:
            meta, rows = load(mid)
            chase = [z for z in rows if z["innings"] == 2]
            self.assertEqual((chase[0]["runs_before"], meta["innings2_post"],
                              meta["innings2_total"]), expected)
            self.assertEqual(chase[-1]["cumulative_runs"]+expected[1], expected[2])

    def test_double_dismissal(self):
        _, rows = load(1384429)
        z = next(r for r in rows if r["wickets_on_ball"] == 2)
        self.assertEqual(z["dismissed_id"], z["batter_id"])
        self.assertEqual(z["second_dismissed_id"], "896d78ad")
        self.assertEqual(z["bowler_wickets"], 1)
        self.assertEqual(z["cumulative_wickets"]-z["wickets_before"], 2)

    def test_wide_and_regular_delivery(self):
        _, rows = load(1000887)
        self.assertTrue(rows[4]["wides"])
        self.assertFalse(rows[4]["ball_faced"])
        self.assertEqual([z["balls_bowled"] for z in rows[:6]], [1,2,3,4,4,5])

    def test_missing_target(self):
        meta, _ = load(1252069)
        self.assertIsNone(meta["target_runs"])
        self.assertIn("missing", meta["state_exclusion"])


class StateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        out = ROOT/"data/processed/state"
        cls.m = pd.read_csv(out/"matches.csv", dtype={"match_id": str}).set_index("match_id")
        cls.b = pd.read_csv(out/"batting.csv", dtype={"batter_id": str}).set_index("batter_id")
        cls.x = pd.read_parquet(out/"deliveries.parquet")
        cls.x = cls.x.loc[cls.x.regulation]

    def test_coverage_and_labels(self):
        m, x = self.m, self.x
        self.assertEqual(set(x.match_id), set(m.index))
        self.assertTrue(m.index.is_unique and self.b.index.is_unique)
        self.assertEqual(m.world_cup.sum(), len(list((ROOT/"data/raw/worldcup").glob("*.csv"))))
        self.assertTrue(x.batting_team_won.isna().eq(x.outcome.isin(["tie","no result"])).all())
        decisive = x.dropna(subset=["batting_team_won"])
        self.assertTrue(decisive.batting_team_won.eq(
            decisive.batting_team.eq(decisive.match_id.map(m.match_winner))).all())
        self.assertFalse(x.loc[x.dl_method.notna(), "state_eligible"].any())
        self.assertTrue(x.target.notna().eq(x.state_eligible & x.innings.eq(2)).all())
        self.assertTrue(x.loc[~x.state_eligible, "balls_remaining"].isna().all())

    def test_state_continuity(self):
        x = self.x
        g = x.groupby(["match_id","innings"])
        self.assertTrue(x.delivery.eq(g.cumcount()+1).all())
        self.assertTrue(x.is_legal.eq(x.wides.eq(0)&x.noballs.eq(0)).all())
        self.assertTrue(x.ball_faced.eq(x.wides.eq(0)).all())
        self.assertTrue(x.balls_bowled.eq(g.is_legal.cumsum()).all())
        self.assertTrue(x.cumulative_wickets.eq(g.wickets_on_ball.cumsum()).all())
        self.assertTrue(x.cumulative_runs.eq(x.runs_before+x.runs_off_bat+x.extras).all())
        self.assertTrue(x.wickets_before.eq(x.cumulative_wickets-x.wickets_on_ball).all())
        self.assertTrue(x.legal_before.eq(x.balls_bowled-x.is_legal.astype(int)).all())
        self.assertTrue(x.runs_before.eq(g.cumulative_runs.shift()).where(x.delivery.gt(1),True).all())
        self.assertTrue(x.innings_end.eq(~x.duplicated(["match_id","innings"],keep="last")).all())
        for i in (1,2):
            t = x[x.innings.eq(i)&x.innings_end].set_index("match_id")
            self.assertTrue((t.cumulative_runs+self.m.loc[t.index,f"innings{i}_post"]).eq(
                self.m.loc[t.index,f"innings{i}_total"]).all())

    def test_accounting(self):
        x, b = self.x, self.b
        self.assertEqual(b.runs.sum(),x.runs_off_bat.sum())
        self.assertEqual(b.dismissals.sum(),x.wickets_on_ball.sum())
        self.assertEqual(b.balls.sum(),x.ball_faced.sum())
        self.assertTrue(b.loc[b.dismissals.eq(0),"average"].isna().all())
        self.assertTrue(x.loc[x.wicket_type.eq("retired hurt"),"wickets_on_ball"].eq(0).all())
        self.assertTrue(x.loc[x.wicket_type.eq("run out"),"bowler_wickets"].eq(0).all())
        self.assertEqual(x.loc[x.batter.eq("Junaid Siddique"),"batter_id"].nunique(),2)
        self.assertEqual(x.loc[x.batter.eq("Shoaib Khan"),"batter_id"].nunique(),2)
        self.assertEqual(x.loc[x.batter.isin(["Yousuf Youhana","Mohammad Yousuf"]),"batter_id"].nunique(),1)
        self.assertEqual(b.loc["ba607b88","dismissals"],251)



    def test_raw_reconciliation(self):
        # Independent scorecard pass. Sum individual extras rather than total extras.
        runs, faced, outs = Counter(), Counter(), Counter()
        appearances = set()
        for path in (ROOT / "data/raw/odis").glob("*.csv"):
            ids, totals, legal = {}, Counter(), Counter()
            winner, target, quota = "", None, None
            with path.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.reader(stream):
                    if row[0] == "info":
                        if row[1] == "registry":
                            ids[row[3]] = row[4]
                        elif row[1] == "winner":
                            winner = row[2]
                        elif row[1] == "target_runs":
                            target = int(row[3])
                        elif row[1] == "target_overs":
                            whole, _, part = row[3].partition(".")
                            quota = int(whole)*6 + int(part or 0)
                    elif row[0] == "penalty_runs":
                        totals[int(row[1])] += int(row[3])
                    elif row[0] == "ball" and row[1] in ("1","2"):
                        i = int(row[1])
                        totals[i] += int(row[7]) + sum(int(v or 0) for v in row[9:14])
                        legal[i] += int(not row[9] and not row[10])
                        for name in (row[4], row[5]):
                            appearances.add((path.stem, i, ids[name]))
                        runs[ids[row[4]]] += int(row[7])
                        faced[ids[row[4]]] += int(not row[9])
                        if row[14] and row[14] != "retired hurt":
                            for kind, name in zip(row[14].split(", "), row[15].split(", "), strict=True):
                                if kind != "retired hurt":
                                    outs[ids[name]] += 1
                                    appearances.add((path.stem, i, ids[name]))
            record = self.m.loc[path.stem].fillna("")
            self.assertEqual(record.match_winner, winner, path.stem)
            self.assertEqual(record.target_runs or None, target, path.stem)
            self.assertEqual(record.target_balls or None, quota, path.stem)
            for i in (1,2):
                self.assertEqual(record[f"innings{i}_total"] or 0, totals[i], path.stem)
                self.assertEqual(record[f"innings{i}_legal"] or 0, legal[i], path.stem)
        counts = Counter(player for _, _, player in appearances)
        self.assertEqual(set(self.b.index), set(counts))
        for pid, row in self.b.iterrows():
            self.assertEqual(row.innings, counts[pid], pid)
            self.assertEqual((row.runs, row.balls, row.dismissals),
                             (runs[pid], faced[pid], outs[pid]), pid)
            if outs[pid]:
                self.assertAlmostEqual(row.average, runs[pid]/outs[pid], delta=.0050001)

if __name__ == "__main__":
    unittest.main()
