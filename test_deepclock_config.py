"""Checks for deepclock_config. Run with: uv run python -m unittest test_deepclock_config -v"""

import unittest
import urllib.error
from datetime import datetime, timedelta, timezone

from deepclock_config import (
    DEFAULT_FORECASTER,
    cap_questions,
    load_settings,
    one_per_type,
    remaining_key_credit_usd,
    spending_allowed,
)


class Question:
    def __init__(self, name, hours_to_close=None, answered=False):
        self.name = name
        self.already_forecasted = answered
        self.close_time = (
            None
            if hours_to_close is None
            else datetime(2027, 1, 1, tzinfo=timezone.utc) + timedelta(hours=hours_to_close)
        )


class Binary(Question):
    pass


class Numeric(Question):
    pass


class Choice(Question):
    pass


def answering(payload):
    def http_get(url, headers):
        assert url == "https://openrouter.ai/api/v1/key"
        assert headers["Authorization"].startswith("Bearer ")
        return payload

    return http_get


def failing(url, headers):
    raise urllib.error.URLError("no network")


class SettingsTest(unittest.TestCase):
    def test_defaults(self):
        s = load_settings({})
        self.assertEqual(s.forecaster, DEFAULT_FORECASTER)
        self.assertEqual(s.researcher, "keenable")
        self.assertEqual(s.predictions_per_question, 3)
        self.assertEqual(s.tournaments, ("minibench",))
        self.assertEqual(s.max_questions_per_run, 8)
        self.assertEqual(s.max_test_questions, 4)
        self.assertEqual(s.min_credit_usd, 1.0)

    def test_empty_values_mean_default(self):
        s = load_settings({"BOT_TOURNAMENTS": "", "BOT_PREDICTIONS_PER_QUESTION": " "})
        self.assertEqual(s.tournaments, ("minibench",))
        self.assertEqual(s.predictions_per_question, 3)

    def test_overrides_and_bounds(self):
        s = load_settings(
            {
                "BOT_TOURNAMENTS": "Seasonal, minibench, nonsense, seasonal",
                "BOT_PREDICTIONS_PER_QUESTION": "50",
                "BOT_MAX_QUESTIONS_PER_RUN": "0",
                "BOT_MIN_CREDIT_USD": "-3",
                "BOT_FORECASTER": " openrouter/google/gemini-helium ",
            }
        )
        self.assertEqual(s.tournaments, ("seasonal", "minibench"))
        self.assertEqual(s.predictions_per_question, 9)
        self.assertEqual(s.max_questions_per_run, 1)
        self.assertEqual(s.min_credit_usd, 0.0)
        self.assertEqual(s.forecaster, "openrouter/google/gemini-helium")

    def test_bad_numbers_fall_back(self):
        s = load_settings({"BOT_PREDICTIONS_PER_QUESTION": "three", "BOT_MIN_CREDIT_USD": "x"})
        self.assertEqual(s.predictions_per_question, 3)
        self.assertEqual(s.min_credit_usd, 1.0)

    def test_only_unknown_tournaments_fall_back(self):
        self.assertEqual(load_settings({"BOT_TOURNAMENTS": "cup"}).tournaments, ("minibench",))


class SpendingTest(unittest.TestCase):
    def test_reads_remaining(self):
        got = remaining_key_credit_usd("k", answering({"data": {"limit": 25, "limit_remaining": 7.5}}))
        self.assertEqual(got, 7.5)

    def test_no_limit_is_unknown(self):
        self.assertIsNone(remaining_key_credit_usd("k", answering({"data": {"limit": None, "limit_remaining": None}})))

    def test_odd_payloads_are_unknown(self):
        for payload in ({}, {"data": []}, [], {"data": {"limit_remaining": "7"}}, {"data": {"limit_remaining": True}}):
            self.assertIsNone(remaining_key_credit_usd("k", answering(payload)))

    def test_network_failure_is_unknown(self):
        self.assertIsNone(remaining_key_credit_usd("k", failing))

    def test_blocks_below_floor(self):
        s = load_settings({})
        ok, why = spending_allowed(s, {"OPENROUTER_API_KEY": "k"}, answering({"data": {"limit_remaining": 0.4}}))
        self.assertFalse(ok)
        self.assertIn("$0.40", why)

    def test_allows_at_and_above_floor(self):
        s = load_settings({})
        for left in (1.0, 12.25):
            ok, _ = spending_allowed(s, {"OPENROUTER_API_KEY": "k"}, answering({"data": {"limit_remaining": left}}))
            self.assertTrue(ok)

    def test_unknown_limit_allows_with_warning_text(self):
        s = load_settings({})
        ok, why = spending_allowed(s, {"OPENROUTER_API_KEY": "k"}, failing)
        self.assertTrue(ok)
        self.assertIn("prepaid balance", why)

    def test_no_key_allows(self):
        ok, _ = spending_allowed(load_settings({}), {}, failing)
        self.assertTrue(ok)

    def test_reason_never_holds_the_key(self):
        s = load_settings({})
        for getter in (failing, answering({"data": {"limit_remaining": 0.1}}), answering({"data": {"limit_remaining": 9}})):
            _, why = spending_allowed(s, {"OPENROUTER_API_KEY": "sk-or-secret"}, getter)
            self.assertNotIn("sk-or-secret", why)


class PickingTest(unittest.TestCase):
    def test_cap_skips_answered_and_sorts_by_close(self):
        qs = [Question("late", 50), Question("done", 1, answered=True), Question("soon", 2), Question("open-ended"), Question("mid", 10)]
        self.assertEqual([q.name for q in cap_questions(qs, 3)], ["soon", "mid", "late"])
        self.assertEqual([q.name for q in cap_questions(qs, 10)], ["soon", "mid", "late", "open-ended"])

    def test_cap_zero_or_empty(self):
        self.assertEqual(cap_questions([Question("a", 1)], 0), [])
        self.assertEqual(cap_questions([], 5), [])

    def test_cap_treats_unknown_answered_state_as_waiting(self):
        q = Question("a", 1)
        q.already_forecasted = None
        self.assertEqual(cap_questions([q], 5), [q])

    def test_cap_handles_naive_times(self):
        a, b = Question("a", 5), Question("b", 1)
        a.close_time = a.close_time.replace(tzinfo=None)
        self.assertEqual([q.name for q in cap_questions([a, b], 2)], ["b", "a"])

    def test_one_per_type_spreads_then_fills(self):
        qs = [Binary("b1"), Binary("b2"), Numeric("n1"), Choice("c1"), Binary("b3")]
        self.assertEqual([q.name for q in one_per_type(qs, 3)], ["b1", "n1", "c1"])
        self.assertEqual([q.name for q in one_per_type(qs, 4)], ["b1", "n1", "c1", "b2"])
        self.assertEqual([q.name for q in one_per_type(qs, 2)], ["b1", "n1"])
        self.assertEqual(one_per_type(qs, 0), [])


if __name__ == "__main__":
    unittest.main()
