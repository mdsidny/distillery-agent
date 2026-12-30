import pytest

from distillery_agent.backend import Backend
from distillery_agent.tools import TOOLS, TurnCounter, run_tool
from tests.conftest import FakeClassifier, FakeClient


@pytest.fixture
def backend(data, tmp_path):
    b = Backend(news_db=data["db"], memory_db=tmp_path / "mem.sqlite", llm_client=FakeClient())
    b.classifier = FakeClassifier({"h0000000000000003": 0.1})
    b.login("u")
    b.open_session("s", "u", 0.5)
    return b


def call(b, name, args, turn=None):
    return run_tool(b, name, args, user_id="u", session_id="s", turn=turn)


def test_every_tool_has_a_closed_schema():
    for t in TOOLS:
        assert t["input_schema"]["additionalProperties"] is False


def test_build_digest_tool(backend):
    r = call(backend, "build_digest", {"tickers": ["ACME"], "start": "2019-01-01", "end": "2019-12-31"})
    assert r["ok"] and r["result"]["counts"]["fetched"] == 3


def test_watchlist_used_when_tickers_omitted(backend):
    backend.set_watchlist("u", ["BETA"])
    r = call(backend, "build_digest", {"start": "2019-01-01", "end": "2019-12-31"})
    assert r["ok"] and r["result"]["tickers"] == ["BETA"]


@pytest.mark.parametrize("name,args,msg", [
    ("delete_everything", {}, "unknown tool"),
    ("build_digest", {"start": "2019-01-01"}, "missing argument: end"),
    ("build_digest", {"start": "2019-01-01", "end": "2019-02-01", "user_id": "someone-else"}, "unknown argument"),
    ("build_digest", {"start": "2019-01-01", "end": "2019-02-01", "cap_usd": 100}, "unknown argument"),
    ("build_digest", {"start": "Jan 1", "end": "2019-02-01"}, "YYYY-MM-DD"),
    ("build_digest", {"start": "2019-01-01", "end": "2019-02-01", "min_materiality": "huge"}, "must be one of"),
    ("fetch_headlines", {"tickers": ["ZZZZ"], "start": "2019-01-01", "end": "2019-02-01"}, "not in the news corpus"),
    ("fetch_headlines", {"tickers": "ACME", "start": "2019-01-01", "end": "2019-02-01"}, "must be a list"),
    ("fetch_headlines", {"tickers": ["ACME"], "start": "2019-01-01", "end": "2019-02-01", "limit": 10_000},
     "between"),
    ("classify_headlines", {"ids": ["x"] * 201}, "more than 200"),
    ("find_similar", {"text": "a", "id": "b"}, "exactly one"),
])
def test_bad_calls_refused_with_a_reason(backend, name, args, msg):
    r = call(backend, name, args)
    assert not r["ok"] and msg in r["error"]


def test_turn_limit(backend):
    turn = TurnCounter(limit=2)
    for _ in range(2):
        assert call(backend, "changes_since_last", {}, turn)["ok"]
    r = call(backend, "changes_since_last", {}, turn)
    assert not r["ok"] and "limit" in r["error"] and len(turn.log) == 3


def test_escalate_requires_known_headline(backend):
    r = call(backend, "escalate_to_llm", {"id": "h00000000000000ff"})
    assert not r["ok"] and "not in the store" in r["error"]
