"""User memory and caches, in one SQLite file (data/memory.sqlite, git-ignored).

Per user, keyed by `user_id`: the Firebase user ID once login works, or "local" before then (the
fallback in the team plan). Firebase handles only sign-in; everything the agent remembers lives here.
  * watchlist and preferences
  * every digest built, with its items, so "what changed since the last check" can be answered
  * headlines already shown, so a new digest can mark what is new
  * a per-session LLM spending ledger, so the dollar cap survives a Streamlit rerun

Shared across users:
  * llm_cache: every answer claude-opus-5 has given, keyed by headline uid + model + prompt version.
    An answer is paid for once.
  * student_cache: the student's raw logits per headline and checkpoint. Cached labels are never
    recomputed.

User IDs are treated as opaque strings. They are checked for shape (no whitespace or control
characters, at most 128 chars) because they arrive from outside, but never interpreted.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

from . import paths, taxonomy
from .types import FIELDS

USER_ID_RE = re.compile(r"[A-Za-z0-9_.:@\-]{1,128}")
LOCAL_USER = "local"

DEFAULT_PREFERENCES = {
    "min_materiality": "low",       # low | medium | high : hide anything below this tier
    "categories": [],               # empty = all categories
    "directions": [],               # empty = all directions
    "max_items": 50,                # longest digest to show
    "include_flagged": True,        # show headlines whose label is a fallback (flagged)
    "newsletter": False,            # opted in to the emailed newsletter (off until the user says yes)
    "newsletter_days": 7,           # how many days of news one newsletter covers (1-31)
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id     TEXT PRIMARY KEY,
    created_at  TEXT NOT NULL,
    last_seen   TEXT NOT NULL,
    email       TEXT,                     -- optional; filled by the login/newsletter side
    preferences TEXT NOT NULL             -- JSON
);
CREATE TABLE IF NOT EXISTS watchlist (
    user_id  TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
    ticker   TEXT NOT NULL,
    added_at TEXT NOT NULL,
    PRIMARY KEY (user_id, ticker)
);
CREATE TABLE IF NOT EXISTS digests (
    digest_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id        TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
    created_at     TEXT NOT NULL,
    tickers        TEXT NOT NULL,         -- JSON list
    start          TEXT NOT NULL,
    end_date       TEXT NOT NULL,
    counts         TEXT NOT NULL,         -- JSON
    cost_usd       REAL NOT NULL,
    stopped_reason TEXT NOT NULL,
    items          TEXT NOT NULL          -- JSON list of DigestItem.to_dict()
);
CREATE INDEX IF NOT EXISTS idx_digests_user ON digests (user_id, digest_id);
CREATE TABLE IF NOT EXISTS shown (
    user_id    TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
    uid        TEXT NOT NULL,
    first_shown TEXT NOT NULL,
    digest_id  INTEGER,
    PRIMARY KEY (user_id, uid)
);
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    cap_usd    REAL NOT NULL,
    spent_usd  REAL NOT NULL DEFAULT 0,
    llm_calls  INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS llm_cache (
    uid            TEXT NOT NULL,
    model          TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    category       TEXT NOT NULL,
    materiality    TEXT NOT NULL,
    direction      TEXT NOT NULL,
    origin         TEXT NOT NULL,         -- 'live' (paid by this app) or 'teacher_batch' (seeded)
    cost_usd       REAL NOT NULL,
    created_at     TEXT NOT NULL,
    PRIMARY KEY (uid, model, prompt_version)
);
CREATE TABLE IF NOT EXISTS newsletter_log (
    -- added after the first release: a NEW table, so existing memory.sqlite files upgrade in place
    newsletter_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
    as_of      TEXT NOT NULL,
    start      TEXT NOT NULL,
    end_date   TEXT NOT NULL,
    sent_at    TEXT NOT NULL,
    email      TEXT,
    uids       TEXT NOT NULL              -- JSON list of headline ids that were in the email
);
CREATE INDEX IF NOT EXISTS idx_newsletter_user ON newsletter_log (user_id, newsletter_id);
CREATE TABLE IF NOT EXISTS student_cache (
    uid        TEXT NOT NULL,
    checkpoint TEXT NOT NULL,             -- sha256 of student.pt
    logits     TEXT NOT NULL,             -- JSON {field: [floats]}
    PRIMARY KEY (uid, checkpoint)
);
"""


class MemoryError_(Exception):
    """Bad input to memory (a malformed user id, an unknown preference key or value)."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def check_user_id(user_id: str) -> str:
    if not isinstance(user_id, str) or not USER_ID_RE.fullmatch(user_id):
        raise MemoryError_("user_id must be 1-128 characters of letters, digits or _ . : @ -")
    return user_id


def validate_preferences(prefs: dict) -> dict:
    """Merge onto the defaults, refusing unknown keys and values outside the taxonomy."""
    unknown = set(prefs) - set(DEFAULT_PREFERENCES)
    if unknown:
        raise MemoryError_(f"unknown preference(s): {', '.join(sorted(unknown))}")
    out = dict(DEFAULT_PREFERENCES)
    out.update(prefs)
    if out["min_materiality"] not in taxonomy.MATERIALITY:
        raise MemoryError_(f"min_materiality must be one of {taxonomy.MATERIALITY}")
    for key, allowed in (("categories", taxonomy.CATEGORIES), ("directions", taxonomy.DIRECTION)):
        if not isinstance(out[key], list) or any(v not in allowed for v in out[key]):
            raise MemoryError_(f"{key} must be a list drawn from {allowed}")
    if not isinstance(out["max_items"], int) or not 1 <= out["max_items"] <= 500:
        raise MemoryError_("max_items must be an integer from 1 to 500")
    for key in ("include_flagged", "newsletter"):
        if not isinstance(out[key], bool):
            raise MemoryError_(f"{key} must be true or false")
    if not isinstance(out["newsletter_days"], int) or isinstance(out["newsletter_days"], bool) \
            or not 1 <= out["newsletter_days"] <= 31:
        raise MemoryError_("newsletter_days must be an integer from 1 to 31")
    return out


class Memory:
    def __init__(self, db_path: Path = paths.MEMORY_DB):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()  # Streamlit may call from several threads
        with self._conn() as con:
            con.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        with self._lock, closing(sqlite3.connect(self.db_path, timeout=30)) as con:
            con.execute("PRAGMA foreign_keys = ON")
            with con:  # commits on success, rolls back on error
                yield con

    # ---- users ------------------------------------------------------------------------------
    def ensure_user(self, user_id: str, email: str | None = None) -> None:
        """Create the user on first sight (e.g. right after a Firebase sign-in); update last_seen."""
        check_user_id(user_id)
        with self._conn() as con:
            con.execute("INSERT INTO users (user_id, created_at, last_seen, email, preferences) "
                        "VALUES (?,?,?,?,?) ON CONFLICT (user_id) DO UPDATE SET last_seen = excluded.last_seen, "
                        "email = COALESCE(excluded.email, users.email)",
                        (user_id, now(), now(), email, json.dumps(DEFAULT_PREFERENCES)))

    def get_user(self, user_id: str) -> dict | None:
        check_user_id(user_id)
        with self._conn() as con:
            r = con.execute("SELECT user_id, created_at, last_seen, email, preferences FROM users "
                            "WHERE user_id = ?", (user_id,)).fetchone()
        if r is None:
            return None
        return {"user_id": r[0], "created_at": r[1], "last_seen": r[2], "email": r[3],
                "preferences": json.loads(r[4]), "watchlist": self.get_watchlist(user_id)}

    def delete_user(self, user_id: str) -> None:
        """Remove everything stored about one user (shared caches hold no personal data)."""
        check_user_id(user_id)
        with self._conn() as con:
            con.execute("DELETE FROM users WHERE user_id = ?", (user_id,))

    # ---- preferences and watchlist ----------------------------------------------------------
    def get_preferences(self, user_id: str) -> dict:
        self.ensure_user(user_id)
        with self._conn() as con:
            raw = con.execute("SELECT preferences FROM users WHERE user_id = ?", (user_id,)).fetchone()[0]
        return {**DEFAULT_PREFERENCES, **json.loads(raw)}

    def set_preferences(self, user_id: str, changes: dict) -> dict:
        merged = validate_preferences({**self.get_preferences(user_id), **changes})
        with self._conn() as con:
            con.execute("UPDATE users SET preferences = ? WHERE user_id = ?", (json.dumps(merged), user_id))
        return merged

    def get_watchlist(self, user_id: str) -> list[str]:
        check_user_id(user_id)
        with self._conn() as con:
            return [r[0] for r in con.execute("SELECT ticker FROM watchlist WHERE user_id = ? ORDER BY ticker",
                                              (user_id,))]

    def set_watchlist(self, user_id: str, tickers: list[str]) -> list[str]:
        """Replace the watchlist. Tickers should already be validated against the store."""
        self.ensure_user(user_id)
        clean = sorted({t.strip().upper() for t in tickers if t and t.strip()})
        with self._conn() as con:
            con.execute("DELETE FROM watchlist WHERE user_id = ?", (user_id,))
            con.executemany("INSERT INTO watchlist VALUES (?,?,?)", [(user_id, t, now()) for t in clean])
        return clean

    # ---- digests and what has been shown ----------------------------------------------------
    def save_digest(self, digest) -> int:
        """Persist a Digest and mark its headlines as shown. Returns the new digest_id."""
        self.ensure_user(digest.user_id)
        items = [i.to_dict() for i in digest.items]
        with self._conn() as con:
            cur = con.execute(
                "INSERT INTO digests (user_id, created_at, tickers, start, end_date, counts, cost_usd, "
                "stopped_reason, items) VALUES (?,?,?,?,?,?,?,?,?)",
                (digest.user_id, digest.created_at or now(), json.dumps(digest.tickers), digest.start,
                 digest.end, json.dumps(digest.counts), digest.cost_usd, digest.stopped_reason,
                 json.dumps(items)))
            digest_id = cur.lastrowid
            con.executemany("INSERT OR IGNORE INTO shown VALUES (?,?,?,?)",
                            [(digest.user_id, i["uid"], now(), digest_id) for i in items])
        return digest_id

    def shown_uids(self, user_id: str) -> set[str]:
        check_user_id(user_id)
        with self._conn() as con:
            return {r[0] for r in con.execute("SELECT uid FROM shown WHERE user_id = ?", (user_id,))}

    def list_digests(self, user_id: str, limit: int = 20) -> list[dict]:
        check_user_id(user_id)
        with self._conn() as con:
            rows = con.execute("SELECT digest_id, created_at, tickers, start, end_date, counts, cost_usd, "
                               "stopped_reason FROM digests WHERE user_id = ? ORDER BY digest_id DESC LIMIT ?",
                               (user_id, limit)).fetchall()
        return [{"digest_id": r[0], "created_at": r[1], "tickers": json.loads(r[2]), "start": r[3],
                 "end": r[4], "counts": json.loads(r[5]), "cost_usd": r[6], "stopped_reason": r[7]}
                for r in rows]

    def get_digest(self, user_id: str, digest_id: int | None = None) -> dict | None:
        """One saved digest (the latest when digest_id is None), including its items."""
        check_user_id(user_id)
        sql = ("SELECT digest_id, created_at, tickers, start, end_date, counts, cost_usd, stopped_reason, "
               "items FROM digests WHERE user_id = ?")
        params: list = [user_id]
        if digest_id is None:
            sql += " ORDER BY digest_id DESC LIMIT 1"
        else:
            sql += " AND digest_id = ?"
            params.append(int(digest_id))
        with self._conn() as con:
            r = con.execute(sql, params).fetchone()
        if r is None:
            return None
        return {"digest_id": r[0], "created_at": r[1], "tickers": json.loads(r[2]), "start": r[3],
                "end": r[4], "counts": json.loads(r[5]), "cost_usd": r[6], "stopped_reason": r[7],
                "items": json.loads(r[8])}

    def changes_since_last(self, user_id: str) -> dict:
        """Compare the two most recent digests: headlines added, dropped, and relabelled."""
        recent = self.list_digests(user_id, limit=2)
        if not recent:
            return {"status": "no_digests"}
        latest = self.get_digest(user_id, recent[0]["digest_id"])
        if len(recent) == 1:
            return {"status": "first_digest", "latest_digest_id": latest["digest_id"],
                    "new": latest["items"], "dropped": [], "relabelled": []}
        previous = self.get_digest(user_id, recent[1]["digest_id"])
        before = {i["uid"]: i for i in previous["items"]}
        after = {i["uid"]: i for i in latest["items"]}
        relabelled = [{"uid": u, "title": after[u]["title"], "before": before[u]["labels"],
                       "after": after[u]["labels"]}
                      for u in after.keys() & before.keys() if after[u]["labels"] != before[u]["labels"]]
        return {"status": "compared", "latest_digest_id": latest["digest_id"],
                "previous_digest_id": previous["digest_id"],
                "new": [after[u] for u in after if u not in before],
                "dropped": [before[u] for u in before if u not in after],
                "relabelled": relabelled}

    # ---- spending ledger --------------------------------------------------------------------
    def open_session(self, session_id: str, user_id: str, cap_usd: float) -> dict:
        """Create the session's ledger, or return the existing one unchanged. The cap is fixed at
        creation: nothing the user types later can raise it."""
        self.ensure_user(user_id)
        if not isinstance(session_id, str) or not session_id or len(session_id) > 128:
            raise MemoryError_("session_id must be 1-128 characters")
        if not isinstance(cap_usd, (int, float)) or isinstance(cap_usd, bool) or not (cap_usd >= 0):
            raise MemoryError_("cap_usd must be zero or more")
        with self._conn() as con:
            con.execute("INSERT OR IGNORE INTO sessions (session_id, user_id, created_at, cap_usd) "
                        "VALUES (?,?,?,?)", (session_id, user_id, now(), float(cap_usd)))
        # A session id already opened by someone else is refused, never handed over: otherwise one
        # user could spend, or read the spending of, another user's ledger.
        return self.session(session_id, user_id)

    def session(self, session_id: str, user_id: str | None = None) -> dict:
        """The session's ledger. With user_id, also checks that the session belongs to that user."""
        with self._conn() as con:
            r = con.execute("SELECT session_id, user_id, cap_usd, spent_usd, llm_calls FROM sessions "
                            "WHERE session_id = ?", (session_id,)).fetchone()
        if r is None:
            raise MemoryError_(f"no session {session_id!r}; open_session first")
        if user_id is not None and r[1] != user_id:
            raise MemoryError_("this session belongs to a different user; open a session of your own")
        return {"session_id": r[0], "user_id": r[1], "cap_usd": r[2], "spent_usd": r[3],
                "llm_calls": r[4], "remaining_usd": max(r[2] - r[3], 0.0)}

    # ---- newsletter -------------------------------------------------------------------------
    def newsletter_subscribers(self) -> list[dict]:
        """Users who opted in, have an email and have a non-empty watchlist."""
        with self._conn() as con:
            rows = con.execute("SELECT user_id, email, preferences FROM users WHERE email IS NOT NULL "
                               "AND email != '' ORDER BY user_id").fetchall()
        out = []
        for uid, email, prefs in rows:
            p = {**DEFAULT_PREFERENCES, **json.loads(prefs)}
            watch = self.get_watchlist(uid)
            if p["newsletter"] and watch:
                out.append({"user_id": uid, "email": email, "watchlist": watch,
                            "newsletter_days": p["newsletter_days"]})
        return out

    def log_newsletter(self, user_id: str, as_of: str, start: str, end: str, email: str | None,
                       uids: list[str]) -> int:
        self.ensure_user(user_id)
        with self._conn() as con:
            cur = con.execute("INSERT INTO newsletter_log (user_id, as_of, start, end_date, sent_at, email, uids) "
                              "VALUES (?,?,?,?,?,?,?)", (user_id, as_of, start, end, now(), email, json.dumps(uids)))
            return cur.lastrowid

    def last_newsletter(self, user_id: str) -> dict | None:
        check_user_id(user_id)
        with self._conn() as con:
            r = con.execute("SELECT newsletter_id, as_of, start, end_date, sent_at, email, uids FROM newsletter_log "
                            "WHERE user_id = ? ORDER BY newsletter_id DESC LIMIT 1", (user_id,)).fetchone()
        return None if r is None else {"newsletter_id": r[0], "as_of": r[1], "start": r[2], "end": r[3],
                                       "sent_at": r[4], "email": r[5], "uids": json.loads(r[6])}

    def try_reserve(self, session_id: str, amount: float) -> bool:
        """Atomically reserve `amount` dollars of the session's cap. False if it would exceed it."""
        with self._conn() as con:
            cur = con.execute("UPDATE sessions SET spent_usd = spent_usd + ? "
                              "WHERE session_id = ? AND spent_usd + ? <= cap_usd + 1e-12",
                              (amount, session_id, amount))
            return cur.rowcount == 1

    def settle(self, session_id: str, reserved: float, actual: float, called: bool) -> None:
        """Replace a reservation by what the call actually cost (actual is never above reserved)."""
        with self._conn() as con:
            con.execute("UPDATE sessions SET spent_usd = MAX(spent_usd - ? + ?, 0), "
                        "llm_calls = llm_calls + ? WHERE session_id = ?",
                        (reserved, actual, 1 if called else 0, session_id))

    # ---- caches -----------------------------------------------------------------------------
    def llm_cache_get(self, uid: str, model: str, prompt_version: str) -> dict | None:
        with self._conn() as con:
            r = con.execute("SELECT category, materiality, direction, origin FROM llm_cache "
                            "WHERE uid = ? AND model = ? AND prompt_version = ?",
                            (uid, model, prompt_version)).fetchone()
        return None if r is None else {"labels": dict(zip(FIELDS, r[:3])), "origin": r[3]}

    def llm_cache_put(self, uid: str, model: str, prompt_version: str, labels: dict,
                      origin: str, cost_usd: float) -> None:
        with self._conn() as con:
            con.execute("INSERT OR REPLACE INTO llm_cache VALUES (?,?,?,?,?,?,?,?,?)",
                        (uid, model, prompt_version, labels["category"], labels["materiality"],
                         labels["direction"], origin, float(cost_usd), now()))

    def llm_cache_seed(self, rows: list[tuple[str, dict]], model: str, prompt_version: str) -> int:
        """Load answers already paid for (the teacher's batch labels). Never overwrites a live answer."""
        with self._conn() as con:
            cur = con.executemany(
                "INSERT OR IGNORE INTO llm_cache VALUES (?,?,?,?,?,?,?,?,?)",
                [(uid, model, prompt_version, lab["category"], lab["materiality"], lab["direction"],
                  "teacher_batch", 0.0, now()) for uid, lab in rows])
            return cur.rowcount

    def llm_cache_size(self) -> int:
        with self._conn() as con:
            return con.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0]

    def student_cache_get(self, uids: list[str], checkpoint: str) -> dict[str, dict]:
        out: dict[str, dict] = {}
        uids = list(dict.fromkeys(uids))
        with self._conn() as con:
            for i in range(0, len(uids), 900):
                chunk = uids[i:i + 900]
                for uid, raw in con.execute(
                        f"SELECT uid, logits FROM student_cache WHERE checkpoint = ? AND uid IN "
                        f"({','.join('?' * len(chunk))})", [checkpoint, *chunk]):
                    out[uid] = json.loads(raw)
        return out

    def student_cache_put(self, rows: dict[str, dict], checkpoint: str) -> None:
        with self._conn() as con:
            con.executemany("INSERT OR REPLACE INTO student_cache VALUES (?,?,?)",
                            [(uid, checkpoint, json.dumps(z)) for uid, z in rows.items()])
