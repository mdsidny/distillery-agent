"""The digest pipeline: fetch -> classify -> route by confidence -> check and rank -> save.

This is the per-headline work, and it never goes through the chat LLM: the orchestrator calls
build_digest once and gets back a finished, checked, saved digest. That keeps the expensive model
out of the loop over headlines and makes every limit below enforceable in code.

Routing: a headline whose least confident field is below the calibrated cutoff is "unsure". Unsure
headlines are escalated most-unsure first, so if money or the call limit runs out it is the least
doubtful ones that keep the student's label. An unsure headline that is not escalated, or whose
escalation fails, keeps the student's label and is flagged.

Limits, any of which ends the turn early with a stated reason:
  * max_headlines: a very large result set is cut to the newest N (reported, never silent)
  * max_llm_calls: live LLM calls per digest (cache hits are free and do not count)
  * the session's dollar cap, enforced in llm.Escalator before every call
"""

from __future__ import annotations

import time
from datetime import datetime, timezone

from . import taxonomy
from .classifier import Classifier
from .llm import Escalator
from .memory import Memory, validate_preferences
from .store import NewsStore, StoreError
from .types import (FIELDS, SOURCE_LLM_FAILED, SOURCE_STUDENT, SOURCE_UNCERTAIN, ActionLogEntry, Digest,
                    DigestItem)

MAX_HEADLINES = 1_000
MAX_LLM_CALLS = 25
MATERIALITY_RANK = {m: i for i, m in enumerate(taxonomy.MATERIALITY)}  # low 0, medium 1, high 2
ALLOWED = {"category": taxonomy.CATEGORIES, "materiality": taxonomy.MATERIALITY,
           "direction": taxonomy.DIRECTION}


class DigestError(Exception):
    pass


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


def build_digest(*, store: NewsStore, classifier: Classifier, escalator: Escalator, memory: Memory,
                 user_id: str, session_id: str, tickers: list[str], start: str, end: str,
                 preferences: dict | None = None, max_headlines: int = MAX_HEADLINES,
                 max_llm_calls: int = MAX_LLM_CALLS, save: bool = True) -> Digest:
    memory.ensure_user(user_id)
    memory.session(session_id, user_id)   # the ledger must exist and be this user's
    prefs = validate_preferences({**memory.get_preferences(user_id), **(preferences or {})})
    if not 0 <= max_llm_calls <= 200:
        raise DigestError("max_llm_calls must be between 0 and 200")
    actions: list[ActionLogEntry] = []

    # 1. fetch ---------------------------------------------------------------------------------
    t0 = time.perf_counter()
    total = store.count(tickers, start, end) if not store.unknown_tickers(tickers) else None
    headlines = store.fetch(tickers, start, end, limit=max_headlines)   # raises StoreError on bad input
    truncated = total is not None and total > len(headlines)
    actions.append(ActionLogEntry("fetch_headlines", f"{len(headlines)} headline(s)"
                                  + (f" (newest {len(headlines)} of {total})" if truncated else ""), _ms(t0)))
    tickers = sorted({h.ticker for h in headlines} | {t.strip().upper() for t in tickers})

    # 2. classify ------------------------------------------------------------------------------
    t0 = time.perf_counter()
    preds = {c.uid: c for c in classifier.classify([h.uid for h in headlines])}
    cutoff = classifier.cutoff if headlines else 0.0
    actions.append(ActionLogEntry("classify_headlines", f"{len(preds)} labelled by the student", _ms(t0)))

    # 3. route ---------------------------------------------------------------------------------
    unsure = sorted((h for h in headlines if preds[h.uid].min_confidence < cutoff),
                    key=lambda h: (preds[h.uid].min_confidence, h.uid))
    decided: dict[str, tuple[dict, str, bool, str]] = {}   # uid -> labels, source, flagged, note
    live_calls, cost, stopped = 0, 0.0, "complete"
    budget_gone = False
    cache_hits = 0
    for h in unsure:
        # Once the money is gone or the call limit is reached, cached answers are still used (they
        # are free); only new live calls stop.
        allow_live = not budget_gone and live_calls < max_llm_calls
        r = escalator.escalate(h.uid, h.title, session_id, allow_live=allow_live)
        live_calls += int(r.attempted)
        cost += r.cost_usd
        if r.ok:
            decided[h.uid] = (r.labels, r.source, False, "")
            if r.attempted:
                actions.append(ActionLogEntry("escalate_to_llm", f"{h.uid}: live answer",
                                              round(r.latency_ms, 1), r.cost_usd))
            else:
                cache_hits += 1
            continue
        if r.error == "budget exhausted":
            budget_gone = True
            stopped = "budget_exhausted"
        elif r.error == "call limit reached" and stopped == "complete":
            stopped = "call_limit"
        source = SOURCE_LLM_FAILED if r.attempted else SOURCE_UNCERTAIN
        decided[h.uid] = (preds[h.uid].labels, source, True, f"LLM not used: {r.error}")
        if r.attempted:
            actions.append(ActionLogEntry("escalate_to_llm", f"{h.uid}: failed ({r.error})",
                                          round(r.latency_ms, 1), r.cost_usd))
    if cache_hits:
        actions.append(ActionLogEntry("escalate_to_llm", f"{cache_hits} answered from the LLM cache (no cost)", 0.0))
    not_escalated = [d for d in decided.values() if d[1] == SOURCE_UNCERTAIN]
    if not_escalated:
        actions.append(ActionLogEntry("escalate_to_llm", f"{len(not_escalated)} unsure headline(s) kept the "
                                      f"student label, flagged ({not_escalated[0][3]})", 0.0))

    # 4. check and rank ------------------------------------------------------------------------
    t0 = time.perf_counter()
    shown_before = memory.shown_uids(user_id)
    items: list[DigestItem] = []
    for h in headlines:
        labels, source, flagged, note = decided.get(h.uid, (preds[h.uid].labels, SOURCE_STUDENT, False, ""))
        if any(labels.get(f) not in ALLOWED[f] for f in FIELDS):   # output guardrail: never show a bad label
            raise DigestError(f"internal error: label outside the taxonomy for {h.uid}: {labels}")
        if h.uid not in shown_before:
            note = ("new; " + note) if note else "new"
        items.append(DigestItem(headline=h, labels=dict(labels), confidence=dict(preds[h.uid].confidence),
                                source=source, flagged=flagged, note=note))
    counts = {"fetched": len(headlines), "matching_in_range": total if total is not None else len(headlines),
              "truncated": int(truncated), "unsure": len(unsure),
              "escalated_ok": sum(1 for i in items if i.source in ("llm", "llm_cache")),
              "live_llm_calls": live_calls, "flagged": sum(1 for i in items if i.flagged)}
    kept = [i for i in items if _passes(i, prefs)]
    kept.sort(key=lambda i: (-MATERIALITY_RANK[i.labels["materiality"]], i.flagged,
                             _neg_date(i.headline.published_at), i.headline.uid))
    kept = [DigestItem(**{**i.__dict__, "rank": n}) for n, i in enumerate(kept[:prefs["max_items"]], start=1)]
    counts["shown"] = len(kept)
    counts["hidden_by_preferences"] = len(items) - len([i for i in items if _passes(i, prefs)])
    actions.append(ActionLogEntry("check_and_rank", f"{len(kept)} shown after preferences", _ms(t0)))

    digest = Digest(user_id=user_id, tickers=tickers, start=str(start), end=str(end), items=kept,
                    counts=counts, cost_usd=round(cost, 6), stopped_reason=stopped, actions=actions,
                    created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    # 5. save ----------------------------------------------------------------------------------
    if save:
        t0 = time.perf_counter()
        digest.digest_id = memory.save_digest(digest)
        actions.append(ActionLogEntry("save_digest", f"digest #{digest.digest_id}", _ms(t0)))
    return digest


def _passes(item: DigestItem, prefs: dict) -> bool:
    lab = item.labels
    if MATERIALITY_RANK[lab["materiality"]] < MATERIALITY_RANK[prefs["min_materiality"]]:
        return False
    if prefs["categories"] and lab["category"] not in prefs["categories"]:
        return False
    if prefs["directions"] and lab["direction"] not in prefs["directions"]:
        return False
    return prefs["include_flagged"] or not item.flagged


def _neg_date(iso: str) -> str:
    """Sort key that puts later timestamps first while keeping a stable string comparison."""
    return "".join(chr(0x10FFFF - ord(c)) for c in iso)


__all__ = ["build_digest", "DigestError", "StoreError", "MAX_HEADLINES", "MAX_LLM_CALLS"]
