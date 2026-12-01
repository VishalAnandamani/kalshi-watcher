"""Unit tests for the Phase 1 watcher (stdlib unittest, no network except
the live tests, which are skipped unless --live is passed).

Run:  python3 -m unittest discover -s tests -v
Live: WATCHER_LIVE=1 python3 -m unittest discover -s tests -v
      (hits Kalshi + ESPN)
"""
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

LIVE = os.environ.get("WATCHER_LIVE") == "1"

from watcher.feeds import parse_score_string, _overs_float_to_balls  # noqa: E402
from watcher.kalshi import Quote  # noqa: E402
from watcher.matching import names_match, best_team_match  # noqa: E402
from watcher.model import ChaseModel, state_features  # noqa: E402


class TestScoreParsing(unittest.TestCase):
    def test_full_score(self):
        p = parse_score_string("152/5 (16.4/20 ov, target 226)")
        self.assertEqual(p, {"runs": 152, "wickets": 5, "balls_bowled": 100,
                             "balls_limit": 120, "target": 226})

    def test_first_innings(self):
        p = parse_score_string("139/2 (13.4/20 ov)")
        self.assertEqual(p["runs"], 139)
        self.assertEqual(p["balls_bowled"], 82)
        self.assertIsNone(p["target"])

    def test_completed_total(self):
        p = parse_score_string("225/7")
        self.assertEqual(p["runs"], 225)
        self.assertEqual(p["wickets"], 7)
        self.assertIsNone(p["balls_bowled"])

    def test_empty(self):
        self.assertIsNone(parse_score_string(""))
        self.assertIsNone(parse_score_string(None))

    def test_overs_float(self):
        self.assertEqual(_overs_float_to_balls(16.4), 100)
        self.assertEqual(_overs_float_to_balls(0.0), 0)
        self.assertEqual(_overs_float_to_balls(19.5), 119)


class TestMatching(unittest.TestCase):
    def test_ipl_aliases(self):
        self.assertTrue(names_match("MI", "Mumbai Indians vs CSK"))
        self.assertTrue(names_match("RCB", "Royal Challengers Bengaluru"))
        self.assertTrue(names_match("SRH", "Sunrisers Hyderabad vs RR"))

    def test_containment(self):
        self.assertTrue(names_match("MUM", "Goa vs Mumbai"))
        self.assertTrue(names_match("VIDAR", "Vidarbha vs Mumbai"))

    def test_kerala_keralam(self):
        self.assertTrue(names_match("Keralam", "Kerala vs Andhra"))
        self.assertTrue(names_match("Kerala", "Keralam v Andhra"))

    def test_no_false_match(self):
        self.assertFalse(names_match("MUM", "Goa vs Delhi"))
        self.assertFalse(names_match("CSK", "Mumbai Indians vs RCB"))

    def test_best_team_match(self):
        self.assertEqual(
            best_team_match("Bihar", ["Bihar", "Delhi"]), "Bihar")
        self.assertEqual(
            best_team_match("MUM", ["Mumbai", "Goa"]), "Mumbai")
        self.assertIsNone(best_team_match("XYZ", ["Mumbai", "Goa"]))


class TestKalshiQuote(unittest.TestCase):
    def test_mid_and_spread(self):
        q = Quote({"ticker": "T", "yes_sub_title": "Bihar",
                   "yes_bid_dollars": "0.2100", "yes_ask_dollars": "0.2200",
                   "last_price_dollars": "0.2200",
                   "no_bid_dollars": "0.7800", "no_ask_dollars": "0.7900",
                   "volume_fp": "167.5", "status": "active"})
        self.assertAlmostEqual(q.mid, 0.215)
        self.assertAlmostEqual(q.spread, 0.01)
        self.assertEqual(q.team, "Bihar")

    def test_mid_falls_back_to_last(self):
        q = Quote({"ticker": "T", "yes_sub_title": "X",
                   "yes_bid_dollars": "0.0000", "yes_ask_dollars": "0.0000",
                   "last_price_dollars": "0.6000"})
        self.assertAlmostEqual(q.mid, 0.60)
        self.assertIsNone(q.spread)


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ChaseModel()

    def test_artifact_is_retrained(self):
        self.assertIn("2023, 2024", self.model.trained_on)

    def test_features_match_backtest(self):
        sys.path.insert(0, os.path.expanduser(
            "~/workspace/call-learning-notes/backtest"))
        import numpy as np
        from backtest import features as bt_features
        s = {"balls_remaining": 49, "wickets_remaining": 5,
             "runs_required": 74, "runs_scored": 151, "balls_bowled": 71}
        got = state_features(s)
        want = bt_features(s)
        for g, w in zip(got, want):
            self.assertAlmostEqual(g, float(w), places=9)

    def test_predictions_sane(self):
        # start of an average chase: chasing teams are slight favourites
        # in the modern IPL (Impact Player era), so ~0.55-0.65 is sane
        p0 = self.model.predict({"balls_remaining": 120,
                                 "wickets_remaining": 10,
                                 "runs_required": 170, "runs_scored": 0,
                                 "balls_bowled": 0})
        self.assertGreater(p0, 0.45)
        self.assertLess(p0, 0.65)
        # hopeless chase: very low
        p1 = self.model.predict({"balls_remaining": 12,
                                 "wickets_remaining": 2,
                                 "runs_required": 60, "runs_scored": 140,
                                 "balls_bowled": 108})
        self.assertLess(p1, 0.05)
        # near-certain chase: very high
        p2 = self.model.predict({"balls_remaining": 30,
                                 "wickets_remaining": 9,
                                 "runs_required": 10, "runs_scored": 160,
                                 "balls_bowled": 90})
        self.assertGreater(p2, 0.95)
        # monotonic in runs required (all else equal)
        base = {"balls_remaining": 60, "wickets_remaining": 6,
                "runs_scored": 100, "balls_bowled": 60}
        self.assertGreater(
            self.model.predict({**base, "runs_required": 40}),
            self.model.predict({**base, "runs_required": 90}))

    def test_matches_retrain_check_entry_calibration(self):
        # spot-check: the artifact reproduces the 05d entry calibration
        art_path = os.path.join(ROOT, "model", "retrain_2023_2024.json")
        with open(art_path) as f:
            art = json.load(f)
        thr10 = art["entry_state_calibration"]["thr10"]
        self.assertEqual(thr10["n"], 30)
        self.assertAlmostEqual(thr10["mean_pred_pct"], 7.66, places=1)
        self.assertAlmostEqual(thr10["actual_win_pct"], 10.0, places=1)


@unittest.skipUnless(LIVE, "live test: pass --live to run")
class TestLiveEndpoints(unittest.TestCase):
    def test_kalshi_cricket_series(self):
        from watcher.kalshi import KalshiClient
        k = KalshiClient()
        evs = k.list_events("KXT20MATCH", limit=5)
        self.assertGreater(len(evs), 0)
        mkts = k.get_markets(evs[0]["event_ticker"])
        self.assertGreater(len(mkts), 0)
        self.assertIsNotNone(mkts[0].team)

    def test_espn_series_discovery(self):
        from watcher.feeds import EspnFeed
        series = EspnFeed.discover_series()
        self.assertGreater(len(series), 0)
        self.assertTrue(any("Mushtaq" in s["name"] or "IPL" in s["name"]
                            or s["series_id"] for s in series))


if __name__ == "__main__":
    unittest.main(verbosity=2)
