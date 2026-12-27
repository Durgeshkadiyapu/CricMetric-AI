"""Offline regression checks using real dashboard data and no provider requests."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch, Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"app"))


@unittest.skipUnless(importlib.util.find_spec("langchain_groq"),"Agent dependencies")
class ChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env = patch.dict(os.environ, {"HF_HUB_OFFLINE":"1","ANONYMIZED_TELEMETRY":"False",
                                      "GROQ_API_KEY":"","PYTHON_DOTENV_DISABLED":"1"})
        env.start()
        cls.addClassCleanup(env.stop)
        with patch("dotenv.load_dotenv",return_value=False):
            import agent
        cls.a = agent
        cls.chat = agent.create_cricmetric_agent()

    def ask(self,question,history=()):
        return self.chat.invoke(dict(input=question,chat_history=history))["output"]

    def test_all_ids(self):
        a = self.a
        for row in a.master_df.itertuples():
            self.assertEqual(a.identify(row.batter)[0],[row.batter_id])
            s = json.loads(a.stats_fetcher.invoke(row.batter))
            self.assertEqual(s["batter_id"],row.batter_id)
            self.assertEqual(s["career_runs"],row.career_runs)
            self.assertEqual(s["career_avg"],round(row.career_runs/row.dismissals,2))
            self.assertEqual(s["strike_rate"],round(100*row.career_runs/row.balls,2))
            self.assertEqual(s["matches_batted"],row.innings)
            self.assertEqual(a.similarity_tool.invoke(row.batter).count("similarity:"),5)
            t = a.player_timeline.invoke(row.batter)
            self.assertIn(str(row.first),t)
            self.assertIn(str(row.last),t)

    def test_reviewed_aliases(self):
        import csv
        with (ROOT/"scripts/icc_identities.csv").open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row["batter_id"]:
                    self.assertEqual(self.a.identify(row["Player"]+" stats")[0],[row["batter_id"]])

    def test_identity_safety(self):
        a = self.a
        for name in ["Fake Kohli","Ishant Sharma","Koh","Mal","", ".*"]:
            for tool in [a.stats_fetcher,a.player_timeline,a.shap_explainer_tool,
                         a.similarity_tool,self.chat.tools[-1]]:
                self.assertIn("not found",tool.invoke(name))
            self.assertIn("not found",a.head_to_head_tool.invoke(dict(player1="V Kohli",player2=name)))
        for name in ["Ali","Smith","Sharma","Taylor","Patel","Singh"]:
            for tool in [a.stats_fetcher,a.player_timeline,a.shap_explainer_tool,
                         a.similarity_tool,self.chat.tools[-1]]:
                self.assertIn("Please specify",tool.invoke(name))
            self.assertIn("Please specify",a.head_to_head_tool.invoke(dict(player1=name,player2="MS Dhoni")))
        for name,target in [("Joe Root","JE Root"),("A.B. de Villiers","AB de Villiers"),
                            ("M S Dhoni","MS Dhoni"),("Rohit Sharma","RG Sharma"),
                            ("  viRAt  kohli ","V Kohli"),("Moeen Ali","MM Ali")]:
            self.assertEqual(json.loads(a.stats_fetcher.invoke(name))["name"],target)

    def test_chat_scope(self):
        for q,part in [
          ("How many matches has Sachin Tendulkar played?","SR Tendulkar"),
          ("Kohli vs Ishant Sharma","not found"),("Fake Kohli stats","not found"),
          ("Compare Sharma and Dhoni","Please specify"),("Smith stats","Please specify"),
          ("Kohli vs Virat Kohli","two different"),("How many centuries has Kohli scored?","cannot verify"),
          ("Kohli stats 2023","cannot verify"),("Kohli test average","cannot verify"),
          ("Kohli average against Australia","unavailable"),("What is PPI?","35% PPI"),
          ("Kohli official ICC rating","cannot verify"),("Kohli ICC estimate","Ridge"),
          ("SK Patel stats","pooled estimate"),("Top -1 by PPI","Choose a count"),
          ("How many runs did Virat Kohli score?","14675"),("MS Dhoni last ODI","2019-07-09"),
          ("Who is number one?","1. V Kohli"),("Kohli World Cup runs","cannot verify"),("Kohli strike rate","balls faced"),
          ("MS Dhoni matches","279 matches batted"),("Kohli last match runs","cannot verify")]:
            with self.subTest(q=q):
                self.assertIn(part,self.ask(q))
        self.assertIn("58.47",self.ask("And his average?",[("user","Virat Kohli stats")]))
        self.assertIn("name one",self.ask("his average?",[("user","Kohli vs Dhoni")]))
        self.assertIn("58.47",self.ask("Kohli average"))
        comparison = self.ask("Compare MS Dhoni and AB de Villiers")
        self.assertIn("Recorded runs", comparison)
        self.assertNotIn("s2_score", comparison)
        self.assertEqual(len(self.a.ranking_tool.invoke(dict(metric="FINAL_SCORE",top_n=38)).splitlines()),40)

    def test_generated_content_never_overrides_record(self):
        with patch.dict(os.environ,{"GROQ_API_KEY":"offline-placeholder"}), patch.object(self.chat,"router") as router:
            router.return_value.invoke.return_value = Mock(content="99999",tool_calls=[
                {"name":"stats_fetcher","args":{"player_name":"MS Dhoni"}}])
            result = self.ask("Review Kohli")
            self.assertIn("14675",result)
            self.assertNotIn("99999",result)
            router.return_value.invoke.side_effect = TimeoutError
            self.assertIn("cannot verify",self.ask("Review Kohli"))
            self.assertIn("14675",self.ask("Kohli runs"))

    def test_local_retrieval(self):
        a = self.a
        store, _ = a.build_rag_collections()
        print("Search index",type(store).__name__)
        cards = a.player_cards(store,a.master_df.batter_id.tolist())
        self.assertEqual(set(cards),set(a.master_df.batter_id))
        for pid,card in cards.items():
            self.assertTrue(card.startswith("Player: "+a.registry.labels[pid]+" "))
            self.assertIn(f"Score: {a.records.loc[pid].FINAL_SCORE:.2f}",card)
        self.assertIn("Player: V Kohli",self.chat.tools[-1].invoke("Virat Kohli"))
        self.assertIn("Related cards",self.chat.tools[-1].invoke("dominance"))

    def test_real_chat_page(self):
        from streamlit.testing.v1 import AppTest
        from streamlit import cache_resource
        cache_resource.clear()
        self.addCleanup(cache_resource.clear)
        page = AppTest.from_file(str(ROOT/"app/app.py"),default_timeout=120).run()
        page.radio[0].set_value(page.radio[0].options[6]).run()
        for i,expected in enumerate(["SR Tendulkar (#5)","Top 5 by S2 Contested chase","AB de Villiers (#2)",
                                   "Most similar batters to V Kohli","Era Analysis for 2015","C3 combines"]):
            page.button(key=f"ex_{i}").click().run()
            self.assertFalse(page.exception)
            self.assertIn(expected,page.session_state["messages"][-1]["content"])
        page.chat_input[0].set_value("Sharma stats").run()
        self.assertIn("Please specify",page.session_state["messages"][-1]["content"])
