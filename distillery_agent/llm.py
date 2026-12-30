"""escalate_to_llm: ask claude-opus-5 about one headline the student is unsure of, under a dollar cap.

The request is the teacher's, byte for byte: same model (claude-opus-5), effort (low), system prompt
(taxonomy.SYSTEM_PROMPT, prompt-cached) and JSON output schema as the batch that produced the
training labels (pipeline: code/teacher_label.py request_params). A different model or prompt would
answer a slightly different question than the one the student learned, and the evaluation would no
longer describe what the agent does.

Order of checks for each headline:
  1. Answer cache. Every answer already paid for is reused, including the 43,296 batch labels the
     teacher produced, so a headline from the corpus normally costs nothing.
  2. Budget. Before a live call, the worst case this call can cost is reserved against the session's
     cap. If it does not fit, no call is made. The cap can therefore never be exceeded, even by one
     call. After the call the reservation is replaced by the measured cost.
  3. The call, with a timeout. Any failure (timeout, rate limit, server error, refusal, truncated or
     unparseable output, a label outside the taxonomy) returns ok=False with the reason, and the
     caller keeps the student's label, flagged. Nothing is retried beyond the SDK's own retries.

The headline goes in the user turn as data only. The system prompt tells the model to judge only
the given text, and the JSON schema means the reply can only be three labels from the allowed sets,
so instructions injected into a headline cannot change what this function returns.

No server-side refusal fallback is configured on purpose: a fallback would answer with a different
model than the teacher. A refusal is treated as a failure and the student's label is kept.

The API key comes from $ANTHROPIC_API_KEY or the git-ignored .env file, never from code.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass

from . import paths, taxonomy
from .memory import Memory
from .types import FIELDS, SOURCE_LLM, SOURCE_LLM_CACHE, LLMResult

MODEL = "claude-opus-5"
EFFORT = "low"
# Hash of the exact system prompt. A cached answer is reused only for the same model and prompt.
PROMPT_VERSION = hashlib.sha1(taxonomy.SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:12]

# Published per-million-token rates for claude-opus-5, the same figures the pipeline used.
INPUT_PER_MTOK = 5.0
OUTPUT_PER_MTOK = 25.0
CACHE_READ_MULT = 0.1
CACHE_WRITE_MULT = 1.25           # 5-minute cache lifetime
# Output is three labels. The pipeline's 200 live calls averaged 51 output tokens and none was cut
# off; 512 leaves ten times that headroom while keeping the worst case per call small.
MAX_TOKENS = 512
# Generous upper bound on input tokens: the pipeline measured about 1,750 per call (system prompt
# plus one headline). Headlines in the store are at most 500 characters.
MAX_INPUT_TOKENS = 2_500
WORST_CASE_USD = (MAX_INPUT_TOKENS * INPUT_PER_MTOK * CACHE_WRITE_MULT + MAX_TOKENS * OUTPUT_PER_MTOK) / 1e6
TIMEOUT_S = 30.0
MAX_RETRIES = 2

ALLOWED = {"category": taxonomy.CATEGORIES, "materiality": taxonomy.MATERIALITY,
           "direction": taxonomy.DIRECTION}


def load_dotenv() -> None:
    """KEY=value lines from the external .env, without overriding the real environment."""
    if not paths.ENV_FILE.exists():
        return
    for line in paths.ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def request_params(headline: str) -> dict:
    """The teacher's request (pipeline teacher_label.request_params) with a smaller max_tokens."""
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": [{"type": "text", "text": taxonomy.SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": headline}],
        "output_config": {"format": taxonomy.OUTPUT_CONFIG_FORMAT, "effort": EFFORT},
    }


def call_cost(usage) -> float:
    """Dollars for one real-time call, from the usage the API returned."""
    write = getattr(usage, "cache_creation_input_tokens", 0) or 0
    read = getattr(usage, "cache_read_input_tokens", 0) or 0
    return (usage.input_tokens * INPUT_PER_MTOK
            + read * INPUT_PER_MTOK * CACHE_READ_MULT
            + write * INPUT_PER_MTOK * CACHE_WRITE_MULT
            + usage.output_tokens * OUTPUT_PER_MTOK) / 1e6


def parse_labels(text: str | None) -> dict[str, str] | None:
    """Three labels from the allowed sets, or None. Never trusts the reply's shape."""
    if not text:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    labels = {f: data.get(f) for f in FIELDS}
    return labels if all(labels[f] in ALLOWED[f] for f in FIELDS) else None


def default_client():
    """An Anthropic client, or None when no credentials are configured."""
    load_dotenv()
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        return None
    import anthropic

    return anthropic.Anthropic(timeout=TIMEOUT_S, max_retries=MAX_RETRIES)


@dataclass
class Escalator:
    memory: Memory
    client: object | None = None       # anthropic.Anthropic; tests pass a fake
    live_calls_enabled: bool = True     # False = cache only (demos, tests, no key)
    # True (default): an unsure corpus headline is answered with the teacher's batch label, already
    # paid for, so the LLM is never called on the corpus and a digest costs $0.
    # False (demo mode): batch labels are ignored, so unsure headlines really go to claude-opus-5 and
    # the demo shows the escalation happen. Answers paid for live are still cached and reused, and
    # every call is still under the session's dollar cap. Spends real money on the key's account.
    # Deliberately no environment / .env switch: demo mode must be chosen explicitly for each run, so
    # a setting left behind after a demo can never make later digests spend money unnoticed.
    reuse_teacher_labels: bool = True

    def __post_init__(self):
        if self.client is None and self.live_calls_enabled:
            try:
                self.client = default_client()
            except ImportError:      # the anthropic package is not installed: cache-only, no crash
                self.client = None

    @property
    def can_call(self) -> bool:
        return self.live_calls_enabled and self.client is not None

    def seed_cache_from_teacher(self, store) -> int:
        """Put the teacher's batch labels into the answer cache (idempotent)."""
        uids = [h.uid for h in store.all_headlines()]
        labels = store.teacher_labels(uids)
        return self.memory.llm_cache_seed(list(labels.items()), MODEL, PROMPT_VERSION)

    def escalate(self, uid: str, headline: str, session_id: str, allow_live: bool = True) -> LLMResult:
        """One headline. `allow_live=False` answers from the cache only (the per-turn call limit)."""
        t0 = time.perf_counter()
        hit = self.memory.llm_cache_get(uid, MODEL, PROMPT_VERSION) if uid else None
        if hit is not None and hit["origin"] == "teacher_batch" and not self.reuse_teacher_labels:
            hit = None   # demo mode: a seeded batch label is not a live answer
        if hit is not None:
            return LLMResult(uid=uid, ok=True, labels=hit["labels"], source=SOURCE_LLM_CACHE,
                             latency_ms=(time.perf_counter() - t0) * 1000)
        if not allow_live:
            return LLMResult(uid=uid, ok=False, labels=None, source=SOURCE_LLM, error="call limit reached")
        if not self.can_call:
            return LLMResult(uid=uid, ok=False, labels=None, source=SOURCE_LLM,
                             error="no API key configured" if self.live_calls_enabled else "live calls disabled")
        if not self.memory.try_reserve(session_id, WORST_CASE_USD):
            return LLMResult(uid=uid, ok=False, labels=None, source=SOURCE_LLM, error="budget exhausted")

        import anthropic

        cost, called, error, labels = 0.0, False, None, None
        try:
            msg = self.client.messages.create(**request_params(headline))
            called = True
            cost = min(call_cost(msg.usage), WORST_CASE_USD)
            if msg.stop_reason == "refusal":
                error = "model declined"
            elif msg.stop_reason == "max_tokens":
                error = "reply truncated"
            else:
                text = next((b.text for b in msg.content if getattr(b, "type", "") == "text"), None)
                labels = parse_labels(text)
                if labels is None:
                    error = "reply was not three valid labels"
        except anthropic.APITimeoutError:
            error = "timed out"
        except anthropic.RateLimitError:
            error = "rate limited"
        except anthropic.AuthenticationError:
            error = "API key rejected"
        except anthropic.APIStatusError as exc:
            error = f"API error {exc.status_code}"
        except anthropic.APIConnectionError:
            error = "no connection"
        except Exception as exc:  # anything else: never crash the digest; keep the student's label
            error = f"unexpected error ({type(exc).__name__})"
        finally:
            # A failed request is not billed; one that answered is billed whatever it said.
            self.memory.settle(session_id, reserved=WORST_CASE_USD, actual=cost, called=called)

        ms = (time.perf_counter() - t0) * 1000
        if labels is None:
            return LLMResult(uid=uid, ok=False, labels=None, source=SOURCE_LLM, cost_usd=cost,
                             latency_ms=ms, error=error, attempted=True)
        if uid:
            self.memory.llm_cache_put(uid, MODEL, PROMPT_VERSION, labels, origin="live", cost_usd=cost)
        return LLMResult(uid=uid, ok=True, labels=labels, source=SOURCE_LLM, cost_usd=cost, latency_ms=ms,
                         attempted=True)
