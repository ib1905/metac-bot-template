"""Settings and spending guard for deepclock-bot.

deepclock-bot is a fork of Metaculus's bot template. This module holds the
choices that differ from the template, so main.py stays close to upstream:

- which models forecast, and how many forecasts are made per question
- which tournaments the scheduled run forecasts on
- how many questions one run may take
- when a run is skipped because the OpenRouter key is nearly out of credit

Every setting has a default. A repository variable of the same name overrides
it (GitHub: Settings -> Secrets and variables -> Actions -> Variables).
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Sequence

logger = logging.getLogger(__name__)

DEFAULT_FORECASTER = "openrouter/anthropic/claude-sonnet-5.6"
DEFAULT_HELPER = "openrouter/anthropic/claude-haiku-5.5"
DEFAULT_RESEARCHER = "keenable"
KNOWN_TOURNAMENTS = ("minibench", "seasonal")
OPENROUTER_KEY_URL = "https://openrouter.ai/api/v1/key"

HttpGet = Callable[[str, Mapping[str, str]], Any]


@dataclass(frozen=True)
class Settings:
    forecaster: str
    helper: str
    researcher: str
    predictions_per_question: int
    tournaments: tuple[str, ...]
    max_questions_per_run: int
    max_test_questions: int
    min_credit_usd: float


def _text(env: Mapping[str, str], name: str, default: str) -> str:
    value = (env.get(name) or "").strip()
    return value or default


def _whole(env: Mapping[str, str], name: str, default: int, low: int, high: int) -> int:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("%s=%r is not a whole number; using %s", name, raw, default)
        return default
    return max(low, min(high, value))


def _amount(env: Mapping[str, str], name: str, default: float) -> float:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("%s=%r is not a number; using %s", name, raw, default)
        return default
    return max(0.0, value)


def _tournaments(env: Mapping[str, str]) -> tuple[str, ...]:
    raw = (env.get("BOT_TOURNAMENTS") or "").strip().lower()
    if not raw:
        return ("minibench",)
    picked: list[str] = []
    for part in raw.replace(";", ",").split(","):
        name = part.strip()
        if name in KNOWN_TOURNAMENTS and name not in picked:
            picked.append(name)
        elif name:
            logger.warning("BOT_TOURNAMENTS: %r is not one of %s", name, KNOWN_TOURNAMENTS)
    return tuple(picked) or ("minibench",)


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    env = os.environ if env is None else env
    return Settings(
        forecaster=_text(env, "BOT_FORECASTER", DEFAULT_FORECASTER),
        helper=_text(env, "BOT_HELPER", DEFAULT_HELPER),
        researcher=_text(env, "BOT_RESEARCHER", DEFAULT_RESEARCHER),
        predictions_per_question=_whole(env, "BOT_PREDICTIONS_PER_QUESTION", 3, 1, 9),
        tournaments=_tournaments(env),
        max_questions_per_run=_whole(env, "BOT_MAX_QUESTIONS_PER_RUN", 8, 1, 100),
        max_test_questions=_whole(env, "BOT_MAX_TEST_QUESTIONS", 4, 1, 20),
        min_credit_usd=_amount(env, "BOT_MIN_CREDIT_USD", 1.0),
    )


def _default_http_get(url: str, headers: Mapping[str, str]) -> Any:
    request = urllib.request.Request(url, headers=dict(headers), method="GET")
    with urllib.request.urlopen(request, timeout=20) as response:  # noqa: S310
        return json.loads(response.read().decode("utf-8"))


def remaining_key_credit_usd(api_key: str, http_get: HttpGet | None = None) -> float | None:
    """Credit left under the key's own limit, in USD.

    Returns None when the key has no limit set, or when OpenRouter could not
    be asked. In both cases the amount left is unknown.
    """
    http_get = http_get or _default_http_get
    try:
        payload = http_get(OPENROUTER_KEY_URL, {"Authorization": f"Bearer {api_key}"})
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as error:
        logger.warning("Could not read the OpenRouter key's limit: %s", type(error).__name__)
        return None
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        return None
    remaining = data.get("limit_remaining")
    if isinstance(remaining, bool) or not isinstance(remaining, (int, float)):
        return None
    return float(remaining)


def spending_allowed(
    settings: Settings,
    env: Mapping[str, str] | None = None,
    http_get: HttpGet | None = None,
) -> tuple[bool, str]:
    """Decide whether this run may spend, and say why."""
    env = os.environ if env is None else env
    api_key = (env.get("OPENROUTER_API_KEY") or "").strip()
    if not api_key:
        return True, "no OpenRouter key is set, so there is no key limit to read"
    remaining = remaining_key_credit_usd(api_key, http_get)
    if remaining is None:
        return True, (
            "the OpenRouter key has no readable credit limit; "
            "the prepaid balance is the only cap"
        )
    if remaining < settings.min_credit_usd:
        return False, (
            f"${remaining:.2f} left under the key's limit, "
            f"below the ${settings.min_credit_usd:.2f} floor"
        )
    return True, f"${remaining:.2f} left under the key's limit"


def _closes_first(question: Any) -> tuple[int, datetime]:
    close_time = getattr(question, "close_time", None)
    if not isinstance(close_time, datetime):
        return (1, datetime.max.replace(tzinfo=timezone.utc))
    if close_time.tzinfo is None:
        close_time = close_time.replace(tzinfo=timezone.utc)
    return (0, close_time)


def cap_questions(questions: Sequence[Any], limit: int) -> list[Any]:
    """Unanswered questions, soonest to close first, at most `limit` of them."""
    if limit <= 0:
        return []
    waiting = [q for q in questions if not getattr(q, "already_forecasted", False)]
    waiting.sort(key=_closes_first)
    return waiting[:limit]


def one_per_type(questions: Sequence[Any], limit: int) -> list[Any]:
    """A small spread of question types, for the test run."""
    if limit <= 0:
        return []
    picked: list[Any] = []
    seen: set[str] = set()
    for question in questions:
        kind = type(question).__name__
        if kind not in seen:
            seen.add(kind)
            picked.append(question)
    for question in questions:
        if len(picked) >= limit:
            break
        if not any(question is chosen for chosen in picked):
            picked.append(question)
    return picked[:limit]


def describe(settings: Settings) -> str:
    return (
        f"forecaster={settings.forecaster}, helper={settings.helper}, "
        f"researcher={settings.researcher}, "
        f"predictions per question={settings.predictions_per_question}, "
        f"tournaments={','.join(settings.tournaments)}, "
        f"max questions per run={settings.max_questions_per_run}, "
        f"credit floor=${settings.min_credit_usd:.2f}"
    )
