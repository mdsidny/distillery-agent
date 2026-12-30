"""A stand-in for Backend with the same methods and the same return shapes, and canned data.

For building the front end and the newsletter without the 419 MB checkpoint, the headline CSV or an
API key. Swap one line when the real backend is available:

    from distillery_agent.fake_backend import FakeBackend as Backend      # placeholder
    from distillery_agent.backend import Backend                          # real

Nothing here is real data or a real label: every headline is invented ("Example Corp").
"""

from __future__ import annotations

from datetime import datetime, timezone

from .backend import BackendError
from .memory import DEFAULT_PREFERENCES, validate_preferences

_HEADLINES = [
    ("h00000000000000a1", "EXMP", "2019-03-04", "Example Corp Withdraws Full-Year Guidance",
     {"category": "guidance", "materiality": "high", "direction": "bear"}, 0.97, "student"),
    ("h00000000000000a2", "EXMP", "2019-03-02", "Example Corp Q4 EPS Beats Estimate",
     {"category": "earnings", "materiality": "medium", "direction": "bull"}, 0.52, "llm"),
    ("h00000000000000a3", "SMPL", "2019-02-20", "Sample Inc Agrees To Be Acquired",
     {"category": "merger", "materiality": "high", "direction": "bull"}, 0.48, "student_uncertain"),
    ("h00000000000000a4", "SMPL", "2019-02-11", "Sample Inc To Present At Industry Conference",
     {"category": "other", "materiality": "low", "direction": "neutral"}, 0.99, "student"),
]


def _item(row, rank):
    uid, tk, day, title, labels, conf, source = row
    return {"uid": uid, "ticker": tk, "published": day, "published_at": f"{day}T00:00:00Z", "title": title,
            "url": "", "publisher": "", "labels": dict(labels),
            "confidence": {"category": conf, "materiality": max(conf, 0.9), "direction": max(conf, 0.9)},
            "min_confidence": conf, "source": source, "flagged": source.startswith("student_"),
            "rank": rank, "note": "new"}


class FakeBackend:
    def __init__(self, *args, **kwargs):
        self._users: dict[str, dict] = {}
        self._digests: dict[str, list[dict]] = {}
        self._sessions: dict[str, dict] = {}

    def status(self) -> dict:
        return {"headlines": len(_HEADLINES), "tickers": 2, "first_date": "2019-01-01", "last_date": "2019-12-31",
                "model_files_present": False, "llm_live_calls_available": False, "demo_live_llm": False,
                "llm_cached_answers": 0, "llm_worst_case_usd_per_call": 0.0283, "fake": True}

    def login(self, user_id: str = "local", email: str | None = None) -> dict:
        u = self._users.setdefault(user_id, {"user_id": user_id, "email": email, "watchlist": [],
                                             "preferences": dict(DEFAULT_PREFERENCES),
                                             "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        if email:
            u["email"] = email          # like the real backend: a new address replaces the old one
        u["last_seen"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return dict(u)

    def get_user(self, user_id):
        return self._users.get(user_id)

    def delete_user(self, user_id):
        self._users.pop(user_id, None)
        self._digests.pop(user_id, None)

    def get_watchlist(self, user_id):
        return list(self.login(user_id)["watchlist"])

    def set_watchlist(self, user_id, tickers):
        bad = [t for t in tickers if t.upper() not in ("EXMP", "SMPL")]
        if bad:
            raise BackendError(f"not in the news corpus: {', '.join(bad)}")
        self.login(user_id)
        self._users[user_id]["watchlist"] = sorted({t.upper() for t in tickers})
        return self._users[user_id]["watchlist"]

    def get_preferences(self, user_id):
        return dict(self.login(user_id)["preferences"])

    def set_preferences(self, user_id, changes):
        self.login(user_id)
        try:
            p = validate_preferences({**self._users[user_id]["preferences"], **changes})
        except Exception as exc:
            raise BackendError(str(exc)) from exc
        self._users[user_id]["preferences"] = p
        return p

    def open_session(self, session_id, user_id, cap_usd=0.50):
        if session_id in self._sessions and self._sessions[session_id]["user_id"] != user_id:
            raise BackendError("this session belongs to a different user; open a session of your own")
        s = self._sessions.setdefault(session_id, {"session_id": session_id, "user_id": user_id, "cap_usd": cap_usd,
                                                   "spent_usd": 0.0, "llm_calls": 0})
        return {**s, "remaining_usd": s["cap_usd"] - s["spent_usd"]}

    def budget(self, session_id, user_id=None):
        s = self._sessions.get(session_id)
        if s is None:
            raise BackendError(f"no session {session_id!r}; open_session first")
        if user_id is not None and s["user_id"] != user_id:
            raise BackendError("this session belongs to a different user; open a session of your own")
        return {**s, "remaining_usd": s["cap_usd"] - s["spent_usd"]}

    def reserve_chat_spend(self, session_id, user_id, amount_usd):
        s = self._sessions[self.budget(session_id, user_id)["session_id"]]
        if s["spent_usd"] + amount_usd > s["cap_usd"] + 1e-12:
            return False
        s["spent_usd"] += amount_usd
        return True

    def settle_chat_spend(self, session_id, user_id, reserved_usd, actual_usd):
        s = self._sessions[self.budget(session_id, user_id)["session_id"]]
        s["spent_usd"] = max(s["spent_usd"] - reserved_usd + actual_usd, 0.0)
        return self.budget(session_id, user_id)

    def fetch_headlines(self, tickers, start, end, limit=None):
        return [{k: v for k, v in _item(r, 0).items() if k in ("uid", "ticker", "published", "published_at",
                                                                 "title", "url", "publisher")}
                for r in _HEADLINES if r[1] in [t.upper() for t in tickers]][:limit]

    def classify_headlines(self, uids):
        return [{"uid": r[0], "labels": r[4], "confidence": _item(r, 0)["confidence"], "min_confidence": r[5]}
                for r in _HEADLINES if r[0] in uids]

    def escalate_to_llm(self, uid, session_id, user_id=None):
        r = next((r for r in _HEADLINES if r[0] == uid), None)
        if r is None:
            raise BackendError(f"headline id not in the store: {uid}")
        return {"uid": uid, "ok": True, "labels": r[4], "source": "llm_cache", "cost_usd": 0.0, "latency_ms": 0.1,
                "error": None, "attempted": False}

    def find_similar(self, text=None, uid=None, k=5, before=None):
        return [{**_item(r, 0), "similarity": 0.5, "labels": r[4]} for r in _HEADLINES[:k]]

    def build_digest(self, user_id, session_id, tickers, start, end, preferences=None, max_llm_calls=25):
        self.budget(session_id, user_id)
        tickers = [t.upper() for t in (tickers or self.get_watchlist(user_id))]
        if not tickers:
            raise BackendError("no tickers given and the watchlist is empty")
        rows = [r for r in _HEADLINES if r[1] in tickers]
        rows.sort(key=lambda r: r[2], reverse=True)                                   # newest first...
        rows.sort(key=lambda r: {"high": 0, "medium": 1, "low": 2}[r[4]["materiality"]])  # ...within each tier
        items = [_item(r, i) for i, r in enumerate(rows, start=1)]
        d = {"digest_id": len(self._digests.get(user_id, [])) + 1,
             "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "user_id": user_id,
             "tickers": tickers, "start": start, "end": end, "items": items,
             "counts": {"fetched": len(items), "matching_in_range": len(items), "truncated": 0, "unsure": 2,
                        "escalated_ok": 1, "live_llm_calls": 0, "flagged": 1, "shown": len(items),
                        "hidden_by_preferences": 0},
             "cost_usd": 0.0, "stopped_reason": "complete",
             "actions": [{"tool": "fetch_headlines", "detail": f"{len(items)} headline(s)", "ms": 2.0, "cost_usd": 0.0},
                         {"tool": "classify_headlines", "detail": "fake", "ms": 30.0, "cost_usd": 0.0}]}
        self._digests.setdefault(user_id, []).append(d)
        return d

    def get_digest(self, user_id, digest_id=None):
        ds = self._digests.get(user_id, [])
        if not ds:
            return None
        return ds[-1] if digest_id is None else next((d for d in ds if d["digest_id"] == digest_id), None)

    def list_digests(self, user_id, limit=20):
        return [{k: v for k, v in d.items() if k not in ("items", "actions")}
                for d in reversed(self._digests.get(user_id, []))][:limit]

    def changes_since_last(self, user_id):
        ds = self._digests.get(user_id, [])
        if not ds:
            return {"status": "no_digests"}
        return {"status": "first_digest" if len(ds) == 1 else "compared", "latest_digest_id": ds[-1]["digest_id"],
                "new": ds[-1]["items"] if len(ds) == 1 else [], "dropped": [], "relabelled": []}

    def explain(self, user_id, uid):
        r = next((r for r in _HEADLINES if r[0] == uid), None)
        if r is None:
            raise BackendError(f"headline id not in the store: {uid}")
        it = _item(r, 0)
        return {"headline": {k: it[k] for k in ("uid", "ticker", "published", "published_at", "title", "url",
                                                "publisher")},
                "student": {"uid": uid, "labels": r[4], "confidence": it["confidence"], "min_confidence": r[5]},
                "cutoff": 0.565, "in_latest_digest": it, "precedents": [], "taxonomy_note": "fake data"}

    def newsletter_subscribers(self):
        return [{"user_id": u["user_id"], "email": u["email"], "watchlist": u["watchlist"],
                 "newsletter_days": u["preferences"].get("newsletter_days", 7)}
                for u in self._users.values()
                if u.get("email") and u["watchlist"] and u["preferences"].get("newsletter")]

    def build_newsletter(self, user_id, as_of=None, days=None):
        u = self._users.get(user_id)
        if u is None:
            raise BackendError("unknown user; they must log in once first")
        if not u["watchlist"]:
            raise BackendError("this user's watchlist is empty, so there is nothing to send")
        rows = [r for r in _HEADLINES if r[1] in u["watchlist"]]
        items = [{**_item(r, i), "in_previous_newsletter": False} for i, r in enumerate(rows, start=1)]
        days = days or u["preferences"].get("newsletter_days", 7)
        return {"digest_id": None, "user_id": user_id, "tickers": u["watchlist"], "start": "2019-02-26",
                "end": as_of or "2019-03-04", "as_of": as_of or "2019-03-04", "days": days, "items": items,
                "counts": {"fetched": len(items), "shown": len(items)}, "cost_usd": 0.0,
                "stopped_reason": "complete", "actions": [], "email": u.get("email"),
                "opted_in": u["preferences"].get("newsletter", False),
                "disclaimer": "Research tool. Not financial advice."}

    def mark_newsletter_sent(self, user_id, newsletter):
        self._users[user_id]["_last_newsletter"] = {"newsletter_id": 1, "as_of": newsletter["as_of"],
                                                    "uids": [i["uid"] for i in newsletter["items"]]}
        return 1

    def last_newsletter(self, user_id):
        return self._users.get(user_id, {}).get("_last_newsletter")

    def ticker_coverage(self, tickers):
        return [{"ticker": t.upper(), "known": t.upper() in ("EXMP", "SMPL"), "headlines": 2,
                 "first": "2019-02-11", "last": "2019-03-04"} for t in tickers]

    def busiest_tickers(self, n=20, start=None, end=None):
        return [{"ticker": "EXMP", "headlines": 2}, {"ticker": "SMPL", "headlines": 2}][:n]
