"""The one object the rest of the agent talks to.

    from distillery_agent.backend import Backend
    backend = Backend()                       # opens the store and memory; the model loads on first use
    backend.login("firebase-uid-123", email="a@b.com")
    backend.open_session("sess-1", "firebase-uid-123", cap_usd=0.50)
    digest = backend.build_digest("firebase-uid-123", "sess-1", ["KR", "GILD"], "2019-01-01", "2019-12-31")

Every method returns plain dicts and lists (JSON-safe), so the Streamlit app, the newsletter job and
the orchestrator's tool results can use the output directly. docs/backend_interface.md lists every
method and field, and fake_backend.FakeBackend has the same methods with canned data for building the
UI without the model.

Failure handling: no public method lets a raw exception escape. Anything that goes wrong (bad input,
a missing model file, a locked database, an unexpected bug) becomes a BackendError whose message is
safe to show the user, so a chat turn or a newsletter run can report it and carry on. Unexpected
errors are also logged with their traceback (logger "distillery_agent").
"""

from __future__ import annotations

import functools
import logging
import sqlite3
from datetime import timedelta
from pathlib import Path

from . import paths
from .calibration import CalibrationError
from .classifier import Classifier, ModelUnavailable
from .digest import DigestError, build_digest
from .llm import WORST_CASE_USD, Escalator
from .memory import LOCAL_USER, Memory, MemoryError_, check_user_id
from .similar import IndexError_, SimilarIndex
from .store import NewsStore, StoreError, _as_date

DEFAULT_SESSION_CAP_USD = 0.50   # about 200 live escalations at the measured $0.0023 each
NEWSLETTER_SESSION_PREFIX = "newsletter:"   # reserved for build_newsletter's zero-cap ledger
log = logging.getLogger("distillery_agent")


class BackendError(Exception):
    """Anything the caller did wrong or the backend cannot do. The message is user-presentable."""


_EXPECTED = (StoreError, MemoryError_, DigestError, IndexError_, CalibrationError, ModelUnavailable)


def _safe(fn):
    """Turn every failure inside a public method into a BackendError with a readable message."""
    @functools.wraps(fn)
    def inner(*a, **kw):
        try:
            return fn(*a, **kw)
        except BackendError:
            raise
        except _EXPECTED as exc:
            raise BackendError(str(exc)) from exc
        except sqlite3.Error as exc:
            log.exception("database error in %s", fn.__name__)
            raise BackendError("The agent's database is busy or unreadable; please try again. "
                               f"({type(exc).__name__})") from exc
        except Exception as exc:  # a bug: report it without taking the chat down
            log.exception("unexpected error in %s", fn.__name__)
            raise BackendError(f"Something went wrong in {fn.__name__} ({type(exc).__name__}). "
                               "It has been logged; please try again or rephrase.") from exc
    return inner


class Backend:
    def __init__(self, news_db: Path = paths.NEWS_DB, memory_db: Path = paths.MEMORY_DB,
                 checkpoint: Path = paths.CHECKPOINT, live_llm: bool = True, llm_client=None,
                 seed_llm_cache: bool = True, reuse_teacher_labels: bool = True):
        """reuse_teacher_labels=False is demo mode: unsure headlines really go to claude-opus-5
        (spends money on the API key's account, always under the session cap). It can only be
        turned on here, explicitly; there is deliberately no environment or .env switch."""
        try:
            self.store = NewsStore(news_db)
            self.memory = Memory(memory_db)
            self.classifier = Classifier(self.store, self.memory, checkpoint)
            self.escalator = Escalator(self.memory, client=llm_client, live_calls_enabled=live_llm,
                                       reuse_teacher_labels=reuse_teacher_labels)
            # The newsletter runs unattended, so it never makes a live call, whatever the mode above.
            self._newsletter_escalator = Escalator(self.memory, client=None, live_calls_enabled=False,
                                                   reuse_teacher_labels=True)
            if seed_llm_cache and self.memory.llm_cache_size() == 0:
                self.escalator.seed_cache_from_teacher(self.store)
        except StoreError as exc:
            raise BackendError(str(exc)) from exc
        except (sqlite3.Error, OSError) as exc:
            raise BackendError(f"Could not open the agent's data files ({type(exc).__name__}: {exc}).") from exc
        self._similar: SimilarIndex | None = None

    # ---- status -------------------------------------------------------------------------------
    @_safe
    def status(self) -> dict:
        return {"headlines": self.store.meta["headlines"], "tickers": self.store.meta["tickers"],
                "first_date": self.store.meta["first_date"], "last_date": self.store.meta["last_date"],
                "model_files_present": self.classifier.files_present,
                "llm_live_calls_available": self.escalator.can_call,
                "demo_live_llm": not self.escalator.reuse_teacher_labels,
                "llm_cached_answers": self.memory.llm_cache_size(),
                "llm_worst_case_usd_per_call": WORST_CASE_USD}

    def _own_session(self, user_id: str, session_id: str) -> dict:
        """The session must exist and belong to this user: no spending on someone else's ledger."""
        return self.memory.session(session_id, check_user_id(user_id))

    # ---- login and user memory (Firebase uid or "local") --------------------------------------
    @_safe
    def login(self, user_id: str = LOCAL_USER, email: str | None = None) -> dict:
        """Call right after sign-in with the verified Firebase uid (or "local" without Firebase).
        Creates the user on first login. Verify the Firebase ID token BEFORE calling this: the
        backend trusts the uid it is given."""
        self.memory.ensure_user(check_user_id(user_id), email=email)
        return self.memory.get_user(user_id)

    @_safe
    def get_user(self, user_id: str) -> dict | None:
        return self.memory.get_user(user_id)

    @_safe
    def delete_user(self, user_id: str) -> None:
        self.memory.delete_user(user_id)

    @_safe
    def get_watchlist(self, user_id: str) -> list[str]:
        return self.memory.get_watchlist(user_id)

    @_safe
    def set_watchlist(self, user_id: str, tickers: list[str]) -> list[str]:
        if not isinstance(tickers, list) or not all(isinstance(t, str) for t in tickers):
            raise BackendError("tickers must be a list of ticker symbols")
        unknown = self.store.unknown_tickers(tickers)
        if unknown:
            raise BackendError(f"not in the news corpus: {', '.join(unknown)}")
        return self.memory.set_watchlist(user_id, tickers)

    @_safe
    def get_preferences(self, user_id: str) -> dict:
        return self.memory.get_preferences(user_id)

    @_safe
    def set_preferences(self, user_id: str, changes: dict) -> dict:
        if not isinstance(changes, dict):
            raise BackendError("preferences must be given as a dictionary")
        return self.memory.set_preferences(user_id, changes)

    # ---- budget ---------------------------------------------------------------------------------
    @_safe
    def open_session(self, session_id: str, user_id: str, cap_usd: float = DEFAULT_SESSION_CAP_USD) -> dict:
        """Start (or resume) this user's LLM spending ledger. The cap is fixed when first opened, and a
        session id already used by another user is refused."""
        if isinstance(session_id, str) and session_id.startswith(NEWSLETTER_SESSION_PREFIX):
            raise BackendError(f"session ids starting with {NEWSLETTER_SESSION_PREFIX!r} are reserved")
        return self.memory.open_session(session_id, check_user_id(user_id), cap_usd)

    @_safe
    def budget(self, session_id: str, user_id: str | None = None) -> dict:
        """The ledger. Pass user_id to also check the session is this user's (recommended)."""
        return self.memory.session(session_id, user_id)

    @_safe
    def reserve_chat_spend(self, session_id: str, user_id: str, amount_usd: float) -> bool:
        """For the chat brain: reserve the worst case of one chat-model call against the same session
        cap as escalate_to_llm. False when it does not fit (nothing is reserved then)."""
        self._own_session(user_id, session_id)
        if not isinstance(amount_usd, (int, float)) or isinstance(amount_usd, bool) or not 0 <= amount_usd < 100:
            raise BackendError("amount_usd must be a number of dollars")
        return self.memory.try_reserve(session_id, float(amount_usd))

    @_safe
    def settle_chat_spend(self, session_id: str, user_id: str, reserved_usd: float, actual_usd: float) -> dict:
        """Replace a chat reservation by the call's real cost. Does not count toward `llm_calls`, which
        stays the number of escalate_to_llm calls. Returns the updated budget."""
        self._own_session(user_id, session_id)
        self.memory.settle(session_id, reserved=float(reserved_usd), actual=float(actual_usd), called=False)
        return self.memory.session(session_id, user_id)

    # ---- the four tools ----------------------------------------------------------------------
    @_safe
    def fetch_headlines(self, tickers: list[str], start: str, end: str, limit: int | None = None) -> list[dict]:
        return [h.to_dict() for h in self.store.fetch(tickers, start, end, limit)]

    @_safe
    def classify_headlines(self, uids: list[str]) -> list[dict]:
        if not isinstance(uids, list):
            raise BackendError("uids must be a list of headline ids")
        if len(uids) > 2_000:
            raise BackendError("at most 2,000 headlines per call")
        return [c.to_dict() for c in self.classifier.classify(uids)]

    @_safe
    def escalate_to_llm(self, uid: str, session_id: str, user_id: str | None = None) -> dict:
        """Ask the LLM about one headline. Pass user_id so the session's owner is checked."""
        h = self.store.get([uid]).get(uid)
        if h is None:
            raise BackendError(f"headline id not in the store: {uid}")
        self.memory.session(session_id, user_id)  # must exist (and be this user's): no spending without a ledger
        return self.escalator.escalate(uid, h.title, session_id).to_dict()

    @_safe
    def find_similar(self, text: str | None = None, uid: str | None = None, k: int = 5,
                     before: str | None = None) -> list[dict]:
        if self._similar is None:
            self._similar = SimilarIndex(self.store)
        return self._similar.find(text=text, uid=uid, k=k, before=before)

    # ---- the digest (what the orchestrator normally calls) ----------------------------------
    @_safe
    def build_digest(self, user_id: str, session_id: str, tickers: list[str] | None, start: str, end: str,
                     preferences: dict | None = None, max_llm_calls: int = 25) -> dict:
        """Fetch, classify, route, check, rank and save. tickers=None uses the saved watchlist."""
        self._own_session(user_id, session_id)
        tickers = tickers if tickers else self.memory.get_watchlist(user_id)
        if not tickers:
            raise BackendError("no tickers given and the watchlist is empty")
        return build_digest(store=self.store, classifier=self.classifier, escalator=self.escalator,
                            memory=self.memory, user_id=user_id, session_id=session_id, tickers=tickers,
                            start=start, end=end, preferences=preferences,
                            max_llm_calls=max_llm_calls).to_dict()

    @_safe
    def get_digest(self, user_id: str, digest_id: int | None = None) -> dict | None:
        return self.memory.get_digest(user_id, digest_id)

    @_safe
    def list_digests(self, user_id: str, limit: int = 20) -> list[dict]:
        return self.memory.list_digests(user_id, limit)

    @_safe
    def changes_since_last(self, user_id: str) -> dict:
        return self.memory.changes_since_last(user_id)

    @_safe
    def explain(self, user_id: str, uid: str) -> dict:
        """Why a headline got its labels: the student's per-field confidence, where the final label
        came from, and the five most similar earlier headlines with their labels."""
        h = self.store.get([uid]).get(uid)
        if h is None:
            raise BackendError(f"headline id not in the store: {uid}")
        c = self.classifier.classify([uid])[0]
        shown = None
        latest = self.memory.get_digest(user_id)
        if latest:
            shown = next((i for i in latest["items"] if i["uid"] == uid), None)
        try:
            precedents = self.find_similar(uid=uid, k=5, before=h.published)
        except BackendError:
            precedents = []
        return {"headline": h.to_dict(), "student": c.to_dict(), "cutoff": self.classifier.cutoff,
                "in_latest_digest": shown, "precedents": precedents,
                "taxonomy_note": "definitions: distillery_agent/taxonomy.py"}

    # ---- newsletter support (Lookman builds the email, template and scheduler on top) ----------
    @_safe
    def newsletter_subscribers(self) -> list[dict]:
        """[{user_id, email, watchlist, newsletter_days}] for everyone who opted in (preference
        newsletter=true), has an email and has a watchlist."""
        return self.memory.newsletter_subscribers()

    @_safe
    def build_newsletter(self, user_id: str, as_of: str | None = None, days: int | None = None) -> dict:
        """The news for one user's newsletter: their watchlist, the `days` up to and including `as_of`,
        filtered by their preferences and ranked like a digest.

        The corpus is historical (it ends on the store's last_date), so "today" is a replayed date:
        as_of defaults to the last date in the corpus, not the real date. Never makes a live LLM call
        (it runs unattended), so it costs nothing. Not saved as a chat digest; call
        mark_newsletter_sent after the email has actually gone out."""
        user = self.memory.get_user(user_id)
        if user is None:
            raise BackendError("unknown user; they must log in once first")
        prefs = self.memory.get_preferences(user_id)
        days = prefs["newsletter_days"] if days is None else days
        if not isinstance(days, int) or isinstance(days, bool) or not 1 <= days <= 31:
            raise BackendError("days must be an integer from 1 to 31")
        tickers = self.memory.get_watchlist(user_id)
        if not tickers:
            raise BackendError("this user's watchlist is empty, so there is nothing to send")
        end = _as_date(as_of, "as_of") if as_of else self.store.last_date
        start = end - timedelta(days=days - 1)
        session_id = f"{NEWSLETTER_SESSION_PREFIX}{user_id}"
        self.memory.open_session(session_id, user_id, 0.0)   # zero cap: it can never spend
        d = build_digest(store=self.store, classifier=self.classifier, escalator=self._newsletter_escalator,
                         memory=self.memory, user_id=user_id, session_id=session_id, tickers=tickers,
                         start=start.isoformat(), end=end.isoformat(), max_llm_calls=0, save=False).to_dict()
        last = self.memory.last_newsletter(user_id)
        sent_before = set(last["uids"]) if last else set()
        for item in d["items"]:
            item["in_previous_newsletter"] = item["uid"] in sent_before
        d.update({"email": user.get("email"), "as_of": end.isoformat(), "days": days,
                  "opted_in": prefs["newsletter"],
                  "disclaimer": "Research tool. Not financial advice: labels describe news, they do not "
                                "recommend trades."})
        return d

    @_safe
    def mark_newsletter_sent(self, user_id: str, newsletter: dict) -> int:
        """Record that a newsletter from build_newsletter was emailed. Returns its log id."""
        if not isinstance(newsletter, dict) or "items" not in newsletter:
            raise BackendError("pass the dictionary build_newsletter returned")
        return self.memory.log_newsletter(user_id, newsletter["as_of"], newsletter["start"], newsletter["end"],
                                          newsletter.get("email"), [i["uid"] for i in newsletter["items"]])

    @_safe
    def last_newsletter(self, user_id: str) -> dict | None:
        return self.memory.last_newsletter(user_id)

    # ---- helpers for the UI ------------------------------------------------------------------
    @_safe
    def ticker_coverage(self, tickers: list[str]) -> list[dict]:
        return self.store.ticker_coverage(tickers)

    @_safe
    def busiest_tickers(self, n: int = 20, start: str | None = None, end: str | None = None) -> list[dict]:
        return self.store.busiest_tickers(n, start, end)


__all__ = ["Backend", "BackendError", "DEFAULT_SESSION_CAP_USD"]
