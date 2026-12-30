"""Tests for the second round of backend fixes:
1. demo mode that shows live LLM calls, 3. no raw exception ever escapes, 4. sessions belong to one
user, and newsletter support. All offline and free (fake model, fake LLM client)."""

import sqlite3

import pytest

from distillery_agent import llm
from distillery_agent.backend import Backend, BackendError
from distillery_agent.llm import Escalator
from distillery_agent.tools import run_tool
from tests.conftest import FakeClassifier, FakeClient

TEACHER_H4 = {"category": "earnings", "materiality": "medium", "direction": "bull"}   # from conftest
FAKE_LLM = {"category": "legal", "materiality": "high", "direction": "bear"}            # FakeClient's default


def make(data, tmp_path, conf=None, **kw):
    client = kw.pop("llm_client", FakeClient())
    b = Backend(news_db=data["db"], memory_db=tmp_path / "mem.sqlite", llm_client=client, **kw)
    b.classifier = FakeClassifier(conf or {})
    b.login("alice", email="alice@example.com")
    b.open_session("s-alice", "alice", 0.50)
    return b, client


# ---- 1. demo mode ----------------------------------------------------------------------------------

def test_default_reuses_teacher_labels_and_never_calls(data, tmp_path):
    b, client = make(data, tmp_path, {"h0000000000000004": 0.1})
    d = b.build_digest("alice", "s-alice", ["BETA"], "2019-01-01", "2019-12-31")
    item = next(i for i in d["items"] if i["uid"] == "h0000000000000004")
    assert item["source"] == "llm_cache" and item["labels"] == TEACHER_H4
    assert client.requests == [] and d["cost_usd"] == 0 and not b.status()["demo_live_llm"]


def test_demo_mode_really_calls_the_llm_then_reuses_that_answer(data, tmp_path):
    b, client = make(data, tmp_path, {"h0000000000000004": 0.1}, reuse_teacher_labels=False)
    assert b.status()["demo_live_llm"]
    d = b.build_digest("alice", "s-alice", ["BETA"], "2019-01-01", "2019-12-31")
    item = next(i for i in d["items"] if i["uid"] == "h0000000000000004")
    assert item["source"] == "llm" and item["labels"] == FAKE_LLM and len(client.requests) == 1
    assert d["counts"]["live_llm_calls"] == 1 and d["cost_usd"] > 0
    assert any(a["tool"] == "escalate_to_llm" and "live answer" in a["detail"] for a in d["actions"])
    d2 = b.build_digest("alice", "s-alice", ["BETA"], "2019-01-01", "2019-12-31")
    again = next(i for i in d2["items"] if i["uid"] == "h0000000000000004")
    assert again["source"] == "llm_cache" and len(client.requests) == 1     # paid once, even in demo mode


def test_demo_mode_works_on_an_already_seeded_database(data, tmp_path):
    make(data, tmp_path)                                                    # seeds the cache, default mode
    b, client = make(data, tmp_path, {"h0000000000000004": 0.1}, reuse_teacher_labels=False)
    b.build_digest("alice", "s-alice", ["BETA"], "2019-01-01", "2019-12-31")
    assert len(client.requests) == 1


def test_demo_mode_still_respects_the_cap(data, tmp_path):
    b, client = make(data, tmp_path, {"h0000000000000003": 0.1, "h0000000000000004": 0.2},
                     reuse_teacher_labels=False)
    b.open_session("tiny", "alice", 0.0)
    d = b.build_digest("alice", "tiny", ["BETA"], "2019-01-01", "2019-12-31")
    assert client.requests == [] and d["stopped_reason"] == "budget_exhausted"


def test_demo_mode_cannot_be_switched_on_by_environment(monkeypatch, memory):
    monkeypatch.setenv("DISTILLERY_REUSE_TEACHER_LABELS", "0")       # a leftover setting must do nothing
    assert Escalator(memory, client=FakeClient()).reuse_teacher_labels is True


def test_newsletter_session_name_is_reserved(data, tmp_path):
    b, _ = make(data, tmp_path)
    with pytest.raises(BackendError, match="reserved"):
        b.open_session("newsletter:bob", "alice")


# ---- 3. failures never crash ----------------------------------------------------------------------

def test_missing_model_file_gives_an_instruction_not_a_crash(data, tmp_path):
    b = Backend(news_db=data["db"], memory_db=tmp_path / "m.sqlite", checkpoint=tmp_path / "empty",
                llm_client=FakeClient())
    b.login("alice")
    b.open_session("s", "alice")
    assert b.status()["model_files_present"] is False
    with pytest.raises(BackendError, match="model is missing.*shared Drive"):
        b.classify_headlines(["h0000000000000001"])
    with pytest.raises(BackendError, match="model is missing"):
        b.build_digest("alice", "s", ["ACME"], "2019-01-01", "2019-12-31")
    r = run_tool(b, "build_digest", {"tickers": ["ACME"], "start": "2019-01-01", "end": "2019-12-31"},
                 user_id="alice", session_id="s")
    assert not r["ok"] and "model is missing" in r["error"]
    assert b.fetch_headlines(["ACME"], "2019-01-01", "2019-12-31")          # the rest still works


def test_unexpected_bug_becomes_a_readable_error(data, tmp_path, monkeypatch):
    b, _ = make(data, tmp_path)
    monkeypatch.setattr(b.memory, "changes_since_last", lambda uid: {}["boom"])
    with pytest.raises(BackendError, match="Something went wrong in changes_since_last .KeyError."):
        b.changes_since_last("alice")
    r = run_tool(b, "changes_since_last", {}, user_id="alice", session_id="s-alice")
    assert not r["ok"] and "KeyError" in r["error"]


def test_database_error_becomes_a_readable_error(data, tmp_path, monkeypatch):
    b, _ = make(data, tmp_path)

    def locked(uid):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(b.memory, "get_watchlist", locked)
    with pytest.raises(BackendError, match="database is busy"):
        b.get_watchlist("alice")


def test_run_tool_survives_an_exception_from_anywhere(data, tmp_path, monkeypatch):
    import distillery_agent.tools as tools

    b, _ = make(data, tmp_path)
    monkeypatch.setattr(tools, "_dispatch", lambda *a: 1 / 0)
    r = run_tool(b, "get_digest", {}, user_id="alice", session_id="s-alice")
    assert r == {"ok": False, "error": "The get_digest tool failed unexpectedly (ZeroDivisionError); "
                                       "try again or ask differently."}


def test_unexpected_llm_client_error_keeps_student_label(memory):
    memory.open_session("s", "u", 1.0)
    r = Escalator(memory, client=FakeClient([RuntimeError("weird")]), reuse_teacher_labels=False).escalate(
        "hX", "t", "s")
    assert not r.ok and r.error == "unexpected error (RuntimeError)"
    assert memory.session("s")["spent_usd"] == 0                              # reservation released


def test_missing_news_store_is_a_backend_error(tmp_path):
    with pytest.raises(BackendError, match="store build"):
        Backend(news_db=tmp_path / "none.sqlite", memory_db=tmp_path / "m.sqlite", llm_client=FakeClient())


@pytest.mark.parametrize("call", [
    lambda b: b.set_watchlist("alice", "ACME"),
    lambda b: b.set_preferences("alice", ["high"]),
    lambda b: b.classify_headlines("h0000000000000001"),
    lambda b: b.open_session("s2", "alice", "lots"),
])
def test_wrong_argument_types_are_refused_politely(data, tmp_path, call):
    b, _ = make(data, tmp_path)
    with pytest.raises(BackendError):
        call(b)


# ---- 4. sessions belong to one user ---------------------------------------------------------------

def test_another_users_session_id_is_refused(data, tmp_path):
    b, _ = make(data, tmp_path)
    b.login("bob")
    with pytest.raises(BackendError, match="different user"):
        b.open_session("s-alice", "bob")
    assert b.budget("s-alice", "alice")["user_id"] == "alice"                 # alice's ledger untouched


def test_digest_escalation_and_budget_check_the_owner(data, tmp_path):
    b, client = make(data, tmp_path, reuse_teacher_labels=False)
    b.login("bob")
    b.open_session("s-bob", "bob")
    with pytest.raises(BackendError, match="different user"):
        b.build_digest("bob", "s-alice", ["ACME"], "2019-01-01", "2019-12-31")
    with pytest.raises(BackendError, match="different user"):
        b.escalate_to_llm("h0000000000000001", "s-alice", user_id="bob")
    with pytest.raises(BackendError, match="different user"):
        b.budget("s-alice", "bob")
    r = run_tool(b, "escalate_to_llm", {"id": "h0000000000000001"}, user_id="bob", session_id="s-alice")
    assert not r["ok"] and "different user" in r["error"] and client.requests == []
    assert b.budget("s-alice", "alice")["spent_usd"] == 0


# ---- 2. newsletter support -------------------------------------------------------------------------

def test_subscribers_need_opt_in_email_and_watchlist(data, tmp_path):
    b, _ = make(data, tmp_path)
    b.set_watchlist("alice", ["BETA"])
    assert b.newsletter_subscribers() == []                                   # not opted in yet
    b.set_preferences("alice", {"newsletter": True})
    b.login("bob")                                                            # no email
    b.set_watchlist("bob", ["ACME"])
    b.set_preferences("bob", {"newsletter": True})
    b.login("carol", email="c@example.com")                                   # no watchlist
    b.set_preferences("carol", {"newsletter": True})
    assert [s["user_id"] for s in b.newsletter_subscribers()] == ["alice"]


def test_newsletter_window_defaults_to_end_of_corpus_and_never_spends(data, tmp_path):
    b, client = make(data, tmp_path, {"h0000000000000004": 0.1}, reuse_teacher_labels=False)
    b.set_watchlist("alice", ["ACME", "BETA"])
    n = b.build_newsletter("alice")
    assert (n["as_of"], n["start"], n["end"], n["days"]) == ("2019-03-01", "2019-02-23", "2019-03-01", 7)
    assert [i["uid"] for i in n["items"]] == ["h0000000000000004"]
    assert n["items"][0]["source"] == "llm_cache"                             # teacher label, even in demo mode
    assert client.requests == [] and n["cost_usd"] == 0
    assert n["email"] == "alice@example.com" and "Not financial advice" in n["disclaimer"]
    assert b.list_digests("alice") == []                                      # not saved as a chat digest


def test_newsletter_remembers_what_was_sent(data, tmp_path):
    b, _ = make(data, tmp_path)
    b.set_watchlist("alice", ["ACME", "BETA"])
    n = b.build_newsletter("alice", as_of="2019-02-11", days=31)
    assert n["items"] and not any(i["in_previous_newsletter"] for i in n["items"])
    b.mark_newsletter_sent("alice", n)
    assert b.last_newsletter("alice")["uids"] == [i["uid"] for i in n["items"]]
    again = b.build_newsletter("alice", as_of="2019-02-11", days=31)
    assert all(i["in_previous_newsletter"] for i in again["items"])


@pytest.mark.parametrize("kwargs,msg", [
    ({"as_of": "2026-12-04"}, "outside the corpus"),
    ({"as_of": "Dec 4"}, "YYYY-MM-DD"),
    ({"days": 0}, "1 to 31"),
])
def test_newsletter_bad_input(data, tmp_path, kwargs, msg):
    b, _ = make(data, tmp_path)
    b.set_watchlist("alice", ["ACME"])
    with pytest.raises(BackendError, match=msg):
        b.build_newsletter("alice", **kwargs)


def test_newsletter_needs_a_watchlist_and_a_known_user(data, tmp_path):
    b, _ = make(data, tmp_path)
    with pytest.raises(BackendError, match="watchlist is empty"):
        b.build_newsletter("alice")
    with pytest.raises(BackendError, match="unknown user"):
        b.build_newsletter("nobody")


def test_newsletter_preferences_validated(data, tmp_path):
    b, _ = make(data, tmp_path)
    assert b.set_preferences("alice", {"newsletter": True, "newsletter_days": 1})["newsletter_days"] == 1
    for bad in ({"newsletter": "yes"}, {"newsletter_days": 40}):
        with pytest.raises(BackendError):
            b.set_preferences("alice", bad)


def test_llm_module_constants_unchanged():
    assert llm.MODEL == "claude-opus-5" and llm.EFFORT == "low"
