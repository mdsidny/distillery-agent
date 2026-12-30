"""The data shapes the backend hands to the rest of the agent (front end, newsletter, orchestrator).

Everything is a frozen dataclass with `to_dict()`, so it serialises straight to JSON for a tool
result, a Streamlit table or an email template. docs/backend_interface.md describes each field.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

FIELDS = ("category", "materiality", "direction")

# Where a label came from. The front end shows this column, so the user can see which headlines
# the cheap model decided and which went to the LLM.
SOURCE_STUDENT = "student"            # confident: the FinBERT student's own call
SOURCE_LLM = "llm"                    # escalated: a live claude-opus-5 answer
SOURCE_LLM_CACHE = "llm_cache"        # escalated: an answer already paid for (incl. the teacher's batch labels)
SOURCE_UNCERTAIN = "student_uncertain"  # wanted escalation, but budget/limit said no: student label, flagged
SOURCE_LLM_FAILED = "student_llm_failed"  # escalation tried and failed: student label, flagged


@dataclass(frozen=True)
class Headline:
    uid: str
    ticker: str
    published: str      # YYYY-MM-DD (UTC)
    published_at: str   # full UTC timestamp, ISO 8601
    title: str
    url: str = ""
    publisher: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Classification:
    """One headline's three labels, with a calibrated confidence per field."""
    uid: str
    labels: dict[str, str]
    confidence: dict[str, float]

    @property
    def min_confidence(self) -> float:
        return min(self.confidence.values())

    def to_dict(self) -> dict:
        return {**asdict(self), "min_confidence": self.min_confidence}


@dataclass(frozen=True)
class LLMResult:
    """What escalate_to_llm returns. `ok` False means the caller must keep the student's label."""
    uid: str
    ok: bool
    labels: dict[str, str] | None
    source: str                 # SOURCE_LLM or SOURCE_LLM_CACHE when ok
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    error: str | None = None
    attempted: bool = False     # True when a live request was actually sent (counts toward the call limit)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class DigestItem:
    headline: Headline
    labels: dict[str, str]
    confidence: dict[str, float]     # the student's calibrated confidence, kept even when overridden
    source: str                      # one of the SOURCE_* constants above
    flagged: bool                    # True when the label is a fallback the user should treat with care
    rank: int = 0
    note: str = ""

    def to_dict(self) -> dict:
        return {**self.headline.to_dict(), "labels": self.labels, "confidence": self.confidence,
                "min_confidence": min(self.confidence.values()), "source": self.source,
                "flagged": self.flagged, "rank": self.rank, "note": self.note}


@dataclass(frozen=True)
class ActionLogEntry:
    """One row of the live action log the front end shows: which tool ran, how long, what it cost."""
    tool: str
    detail: str
    ms: float
    cost_usd: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Digest:
    user_id: str
    tickers: list[str]
    start: str
    end: str
    items: list[DigestItem]
    counts: dict[str, int] = field(default_factory=dict)
    cost_usd: float = 0.0
    stopped_reason: str = "complete"   # complete | budget_exhausted | call_limit
    actions: list[ActionLogEntry] = field(default_factory=list)
    digest_id: int | None = None
    created_at: str = ""

    def to_dict(self) -> dict:
        return {"digest_id": self.digest_id, "created_at": self.created_at, "user_id": self.user_id,
                "tickers": self.tickers, "start": self.start, "end": self.end,
                "items": [i.to_dict() for i in self.items], "counts": self.counts,
                "cost_usd": self.cost_usd, "stopped_reason": self.stopped_reason,
                "actions": [a.to_dict() for a in self.actions]}
