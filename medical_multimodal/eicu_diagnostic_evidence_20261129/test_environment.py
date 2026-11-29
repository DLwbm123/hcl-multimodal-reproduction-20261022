"""Checks for the fixed diagnostic environment and leakage scrubbing."""
import unittest

from diagnostic_env import ACTIONS, BUDGET, PANELS, Episode, encode, parse
from prepare import LEAKAGE, within


def case():
    return {"label": "dka", "age": "", "sex": "", "admission_source": "",
            "text": {key: [] for key in PANELS}}


class Contract(unittest.TestCase):
    def test_json(self):
        for action in ACTIONS:
            self.assertEqual(parse(encode(action)), action)
        with self.assertRaises(ValueError):
            parse('{"action":"request","category":"diagnosis"}')

    def test_no_repeats_budget_reward(self):
        episode = Episode(case())
        for panel in list(PANELS)[:BUDGET]:
            action = ("request", panel)
            episode.step(action)
            self.assertNotIn(action, episode.legal())
        self.assertTrue(all(kind == "diagnose" for kind, _ in episode.legal()))
        episode.step(("diagnose", "dka"))
        self.assertEqual(episode.result()["reward"], 0.75)

    def test_guard_redecides_and_reserves_budget(self):
        episode = Episode(case(), guarded=True)
        episode.step(("diagnose", "dka"))
        self.assertIsNone(episode.prediction)
        self.assertEqual(episode.requests, [("chemistry", "guard"), ("blood_gas", "guard")])
        episode.step(("diagnose", "ami"))
        self.assertIsNone(episode.prediction)
        episode.step(("diagnose", "ami"))
        self.assertEqual(episode.result()["guard_triggers"], 2)
        self.assertEqual(episode.result()["reward"], -1.15)

        episode = Episode(case(), guarded=True)
        for panel in ("vitals", "liver_pancreas", "exam", "history"):
            episode.step(("request", panel))
        self.assertNotIn(("request", "chemistry"), episode.legal())
        self.assertNotIn(("diagnose", "dka"), episode.legal())
        episode.step(("diagnose", "chf"))
        episode.step(("diagnose", "ami"))
        self.assertTrue(episode.result()["guard_compliant"])

    def test_full_evidence_and_leakage(self):
        episode = Episode(case(), all_evidence=True)
        self.assertEqual(len(episode.requests), 8)
        self.assertTrue(all(kind == "diagnose" for kind, _ in episode.legal()))
        for token in ("Septic Shock", "GI-bleeding", "DKA", "NSTEMI", "heart failure"):
            self.assertIsNotNone(LEAKAGE.search(token))
        self.assertIsNone(LEAKAGE.search("No wheezing"))
        self.assertTrue(within("-360", 0))
        self.assertFalse(within("-361", 10))
        self.assertFalse(within("11", 10))


if __name__ == "__main__":
    unittest.main()
