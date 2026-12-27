"""Offline integration tests for the dashboard."""
import importlib.util
import sys
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"app"))
import config


class SnapshotTests(unittest.TestCase):
    def test_rank_and_rating_arithmetic(self):
        import numpy as np
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        p, _, _, _, m = config.snapshot()
        a,b,c = config.weighted(p)
        np.testing.assert_array_equal((a+b+c).round(2),p.FINAL_SCORE)
        tied = p[p.FINAL_RANK.duplicated()].iloc[0]
        self.assertIn("Shared by",config.ranking_reason(tied,p))
        self.assertIn("Highest score",config.ranking_reason(p.iloc[0],p))
        labels = ROOT/"data/processed/rankings/icc_predictions.csv"
        if not labels.exists():
            self.skipTest("Local ICC evaluation labels required")
        import pandas as pd
        y = pd.read_csv(labels,dtype={"batter_id":str}).set_index("batter_id").rating.sort_index()
        x = p.set_index("batter_id")[m["features"]]
        fit = make_pipeline(StandardScaler(),Ridge()).fit(x.loc[y.index],y)
        estimates = [config.icc_effects(row,m)[2] for _,row in p.iterrows()]
        np.testing.assert_allclose(estimates,fit.predict(x),rtol=0,atol=1e-9)
        np.testing.assert_allclose(m["ridge"]["base"],y.mean())

    def test_tree_prediction_reference(self):
        import numpy as np
        from xgboost import DMatrix
        p, _, _, _, meta = config.snapshot()
        booster = config.icc_booster(meta["hashes"]["icc_xgb.json"])
        prediction = booster.predict(DMatrix(p[meta["features"]],nthread=1))
        effects = config.tree_contributions(p,meta)
        np.testing.assert_allclose(effects.sum(axis=1),prediction,atol=.001,rtol=0)
        # Saved reference fit in snapshot order. Local additivity alone cannot
        # detect a reader that drops the intercept in both prediction paths.
        self.assertAlmostEqual(float(prediction[0]),875.744263,places=2)

    def test_displayed_components_and_rates(self):
        import numpy as np
        p, _, timeline, eras, meta = config.snapshot()
        cols = meta["features"]
        for name, keys, weights in [
            ("PPI", cols[:4], (.25, .30, .25, .20)),
            ("CFS", cols[4:7], (.40, .35, .25)),
            ("ENS", cols[7:], (.35, .30, .35)),
        ]:
            score = sum(p[key] * weight for key, weight in zip(keys, weights))
            np.testing.assert_allclose(p[name], score, atol=.0050001, rtol=0)
        np.testing.assert_array_equal(p.innings, p.batter_id.map(timeline.batter_id.value_counts()))
        np.testing.assert_allclose(eras.Runs_per_ball, eras.runs / eras.balls)
        np.testing.assert_allclose(eras.Era_difficulty, eras.Runs_per_ball.mean() / eras.Runs_per_ball)

    def test_stable_cutoffs(self):
        import pandas as pd
        frame = pd.DataFrame({"score":[7,9,7,6,7]},index=list("abcde"))
        for n, expected in [(0,""),(1,"b"),(2,"bace"),(4,"bace"),(5,"baced")]:
            self.assertEqual(list(config.top_with_ties(frame,"score",n).index), list(expected))

    def test_snapshot(self):
        p, s, t, e, m = config.snapshot()
        self.assertEqual((len(p), len(s), len(t), len(e)), (474, 2370, 32404, 25))
        self.assertTrue(p.batter_id.is_unique)
        self.assertTrue(p.FINAL_RANK.eq(p.FINAL_SCORE.rank(method="min", ascending=False)).all())
        self.assertTrue(s.groupby("batter_id").similar_id.nunique().eq(5).all())
        self.assertFalse(s.batter_id.eq(s.similar_id).any())
        self.assertTrue(p.innings.eq(p.batter_id.map(t.batter_id.value_counts())).all())
        self.assertIn("pooled", config.evidence(p[p.missing_ppi_contexts == 4].iloc[0]))
        with self.assertRaises(ValueError):
            config.checked_bytes(config.DASHBOARD, "players.parquet", "invalid")


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Streamlit UI dependency")
class DashboardTests(unittest.TestCase):
    def setUp(self):
        from streamlit.testing.v1 import AppTest
        self.at = AppTest.from_file(str(ROOT/"app/app.py"), default_timeout=120).run()
        self.assertFalse(self.at.exception)
        self.p, self.s, self.t, *_ = config.snapshot()

    def go(self, i):
        radio = self.at.radio[0]
        radio.set_value(radio.options[i]).run()
        self.assertFalse(self.at.exception)
        return self.at

    def test_rating_overview(self):
        page = str([v.value for v in self.at.markdown])
        self.assertIn("Ridge R²",page)
        self.assertIn("40.39",page)

    def test_rankings(self):
        a = self.go(1)
        a.slider[0].set_value(10).run()
        self.assertIn(f"({len(a.dataframe[0].value)} shown)", str([x.value for x in a.markdown]))
        a.slider[0].set_value(38).run()
        self.assertEqual(len(a.dataframe[0].value), 39)
        a.slider[1].set_value(100).run()
        self.assertTrue(a.info)
        self.assertFalse(a.exception)
        a.slider[1].set_value(0).run()
        a.slider[0].set_value(len(self.p)).run()
        for key in a.selectbox[0].options:
            a.selectbox[0].set_value(key).run()
            table = a.dataframe[0].value
            field = "FINAL_SCORE" if key == "Final Score" else key
            expected = self.p.sort_values(field, ascending=False, kind="stable")
            self.assertEqual(table.Batter.tolist(), expected.batter.tolist())
            self.assertEqual(table.Rank.tolist(), expected.FINAL_RANK.tolist())

    def test_profile_and_comparison(self):
        a = self.go(2)
        for name in ["V Kohli", "MS Dhoni", "SK Patel"]:
            a.selectbox[0].set_value(name).run()
            self.assertFalse(a.exception or a.warning)
            self.assertEqual(len(a.get("plotly_chart")), 3)
        import json
        bars = json.loads(a.get("plotly_chart")[1].proto.spec)["data"][0]
        self.assertEqual(len(bars["y"]), 10)
        self.assertEqual(sum("(pooled)" in label for label in bars["y"]), 4)
        self.assertIn("Ridge regression", str([x.value for x in a.caption]))
        a.checkbox[0].check().run()
        self.assertFalse(a.exception or a.warning)
        self.assertIn("Tree SHAP reference", str([x.value for x in a.caption]))
        self.assertEqual(len(a.get("plotly_chart")), 3)
        a = self.go(3)
        self.assertIn("Weighted PPI", str([x.value for x in a.caption]))
        self.assertTrue(a.dataframe)
        a.selectbox[1].set_value(a.selectbox[0].value).run()
        self.assertTrue(a.info)
        self.assertFalse(a.exception)

    def test_similarity_and_eras(self):
        a = self.go(4)
        a.selectbox[0].set_value("MS Dhoni").run()
        self.assertIn("AD Mathews", str([x.value for x in a.markdown]))
        a = self.go(5)
        original = [x.proto.spec for x in a.get("plotly_chart")]
        self.assertEqual(len(original), 2)
        for option, (lo, hi) in zip(a.selectbox[0].options[1:], [(2002,2008),(2009,2015),(2016,2026)]):
            a.selectbox[0].set_value(option).run()
            self.assertFalse(a.exception)
            charts = a.get("plotly_chart")
            self.assertEqual(len(charts), 2)
            for old, new in zip(original, charts):
                self.assertNotEqual(old, new.proto.spec)
            ids = self.t[self.t.year.between(lo, hi)].batter_id
            expected = self.p[self.p.batter_id.isin(ids)].nlargest(15,"ENS",keep="all")
            self.assertEqual(a.dataframe[0].value.batter.tolist(), expected.batter.tolist())

    def test_chat_ui_offline(self):
        agent = Mock()
        agent.create_cricmetric_agent.return_value.invoke.return_value = {"output":"offline response"}
        with patch.dict(sys.modules, {"agent": agent}):
            a = self.go(6)
            a.button[0].click().run()
            a.chat_input[0].set_value("Test").run()
            self.assertFalse(a.exception)
            self.assertEqual(a.session_state["messages"][-1]["content"], "offline response")
            self.assertEqual(len(a.session_state["messages"]), 4)


@unittest.skipUnless(importlib.util.find_spec("langchain_groq"), "Agent dependencies")
class ToolTests(unittest.TestCase):
    def test_agent_snapshot_offline(self):
        import json
        with patch("dotenv.load_dotenv", return_value=False):
            import agent
        with patch.object(agent, "build_rag_collections", side_effect=ImportError):
            self.assertIn("unavailable", agent.create_rag_tool().invoke("MS Dhoni"))
            with patch.dict("os.environ", {"GROQ_API_KEY":"offline-placeholder"}):
                executor = agent.create_cricmetric_agent()
                self.assertEqual(len(executor.tools), 8)
        for row in agent.master_df.itertuples():
            record = json.loads(agent.stats_fetcher.invoke(row.batter))
            self.assertEqual(record["rank"], row.FINAL_RANK)
            self.assertEqual(record["final_score"], row.FINAL_SCORE)
            for key in ["PPI","CFS","ENS","total_wpa","innings"]:
                self.assertEqual(record[key], getattr(row,key))
        self.assertIn("AD Mathews", agent.similarity_tool.invoke("MS Dhoni"))
        self.assertIn("279", agent.player_timeline.invoke("MS Dhoni"))
        self.assertIn("AB de Villiers", agent.ranking_tool.invoke(dict(metric="FINAL_SCORE", top_n=2)))
        self.assertIn("4.651", agent.era_comparator.invoke(dict(year=2005)))
        self.assertIn("MS Dhoni (#13)", agent.head_to_head_tool.invoke(dict(player1="MS Dhoni",player2="V Kohli")))
        self.assertIn("ICC rating", agent.shap_explainer_tool.invoke("V Kohli"))
        self.assertIn("Ridge",agent.shap_explainer_tool.invoke(dict(player_name="V Kohli",tree=False)))
        self.assertIn("35% PPI",record["ranking_reason"])
