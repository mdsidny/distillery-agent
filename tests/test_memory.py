from types import SimpleNamespace

import pytest

from distillery_agent.memory import DEFAULT_PREFERENCES, MemoryError_


def test_user_created_on_login_and_isolated(memory):
    memory.ensure_user("firebaseUidA", email="a@example.com")
    memory.ensure_user("firebaseUidB")
    memory.set_watchlist("firebaseUidA", ["kr", "GILD", "kr"])
    assert memory.get_watchlist("firebaseUidA") == ["GILD", "KR"]
    assert memory.get_watchlist("firebaseUidB") == []
    assert memory.get_user("firebaseUidA")["email"] == "a@example.com"
    memory.ensure_user("firebaseUidA")                    # a later login does not wipe the email
    assert memory.get_user("firebaseUidA")["email"] == "a@example.com"


@pytest.mark.parametrize("bad", ["", "has space", "x" * 129, "semi;colon", None])
def test_malformed_user_ids_are_refused(memory, bad):
    with pytest.raises(MemoryError_):
        memory.ensure_user(bad)


def test_preferences_validated_against_taxonomy(memory):
    assert memory.get_preferences("u1") == DEFAULT_PREFERENCES
    p = memory.set_preferences("u1", {"min_materiality": "high", "categories": ["merger"]})
    assert p["min_materiality"] == "high" and memory.get_preferences("u1")["categories"] == ["merger"]
    for bad in ({"min_materiality": "huge"}, {"categories": ["crypto"]}, {"colour": "red"}, {"max_items": 0}):
        with pytest.raises(MemoryError_):
            memory.set_preferences("u1", bad)


def test_budget_ledger_never_exceeds_cap(memory):
    memory.open_session("s1", "u1", cap_usd=0.05)
    assert memory.try_reserve("s1", 0.03)
    assert not memory.try_reserve("s1", 0.03)             # would exceed
    memory.settle("s1", reserved=0.03, actual=0.01, called=True)
    s = memory.session("s1")
    assert s["spent_usd"] == pytest.approx(0.01) and s["llm_calls"] == 1
    assert memory.try_reserve("s1", 0.03)                 # room again after settling
    again = memory.open_session("s1", "u1", cap_usd=99)   # reopening cannot raise the cap
    assert again["cap_usd"] == 0.05


def _digest(user, uids, labels=None):
    items = [SimpleNamespace(to_dict=lambda u=u: {"uid": u, "title": u, "labels": (labels or {}).get(
        u, {"category": "other", "materiality": "low", "direction": "neutral"})}) for u in uids]
    return SimpleNamespace(user_id=user, items=items, created_at="", tickers=["ACME"], start="2019-01-01",
                           end="2019-02-01", counts={}, cost_usd=0.0, stopped_reason="complete")


def test_digests_saved_shown_tracked_and_changes_compared(memory):
    assert memory.changes_since_last("u1")["status"] == "no_digests"
    memory.save_digest(_digest("u1", ["a", "b"]))
    assert memory.changes_since_last("u1")["status"] == "first_digest"
    memory.save_digest(_digest("u1", ["b", "c"], {"b": {"category": "legal", "materiality": "high",
                                                         "direction": "bear"}}))
    ch = memory.changes_since_last("u1")
    assert [i["uid"] for i in ch["new"]] == ["c"]
    assert [i["uid"] for i in ch["dropped"]] == ["a"]
    assert ch["relabelled"][0]["uid"] == "b"
    assert memory.shown_uids("u1") == {"a", "b", "c"}
    assert memory.shown_uids("u2") == set()


def test_delete_user_removes_their_data(memory):
    memory.set_watchlist("u1", ["ACME"])
    memory.save_digest(_digest("u1", ["a"]))
    memory.delete_user("u1")
    assert memory.get_user("u1") is None and memory.list_digests("u1") == [] and memory.shown_uids("u1") == set()


def test_caches_round_trip(memory):
    memory.llm_cache_seed([("a", {"category": "merger", "materiality": "high", "direction": "bull"})], "m", "p")
    memory.llm_cache_put("a", "m", "p", {"category": "legal", "materiality": "low", "direction": "bear"},
                         origin="live", cost_usd=0.002)
    assert memory.llm_cache_get("a", "m", "p")["origin"] == "live"
    assert memory.llm_cache_seed([("a", {"category": "merger", "materiality": "high", "direction": "bull"})],
                                 "m", "p") == 0                         # seeding never overwrites a live answer
    assert memory.llm_cache_get("a", "m", "other-prompt") is None       # different prompt, not reused
    memory.student_cache_put({"a": {"category": [0.1, 0.2]}}, "ck1")
    assert memory.student_cache_get(["a", "b"], "ck1") == {"a": {"category": [0.1, 0.2]}}
    assert memory.student_cache_get(["a"], "ck2") == {}
