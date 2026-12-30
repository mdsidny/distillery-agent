"""The chat brain: one user message in, one checked reply out (docs/chat_brain_spec.md).

    from distillery_agent.chat import chat, make_client
    client = make_client()                      # reads the key from .env; None when there is no key
    result = chat(backend, client, user_id=uid, session_id=sid, message=text, state=previous_state)
    show(result["reply"]); previous_state = result["state"]

What one turn does:
  1. input check (guardrails.check_user_message): a refused message never reaches the API ($0)
  2. the user's message is appended to the history, with the replayed date when it changed
  3. loop, at most MAX_MODEL_CALLS model calls and TOOL_CALL_LIMIT tool calls: Claude asks for tools,
     every tool runs through tools.run_tool (allow-list, schema, session owner), all results go back
     in one message
  4. reply check (guardrails.check_reply): only the checked text is shown

Money: every chat-model call is under the SAME session dollar cap as escalate_to_llm (spec option a).
Before each call the worst case that call can cost is reserved; if it does not fit, the turn stops
with status "budget_exhausted" and no call is made. After the call the reservation is replaced by
the cost computed from the usage the API returned. Chat calls are not counted in budget()["llm_calls"],
which stays the number of escalate_to_llm calls; chat calls are reported in result["usage"].

History is append-only, as claude-opus-5-5 requires: earlier messages are never edited, and the
assistant's content (thinking blocks included) is stored exactly as returned. A turn that does not end
in a checked answer (refusal, truncation, limits, errors, a blocked reply) keeps only the user's
message and the reply actually shown, so the history never holds a tool call without its result or
text the user was not shown.

chat() never raises: every failure becomes a status and a reply that is safe to show.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import re

from . import llm
from .backend import BackendError
from .guardrails import SYSTEM_RULES, UID_RE, check_reply, check_user_message, safe_error
from .tools import TOOLS, TurnCounter, run_tool, tool_result_block

log = logging.getLogger("distillery_agent")

MODEL = "claude-opus-5-5"          # the chat model; headline labelling stays on claude-opus-5 (llm.py)
MAX_TOKENS = 4_000                 # thinking counts toward this too; replies are short
EFFORT = "low"                     # this model's default is medium; thinking cannot be turned off
BETAS = ["server-side-fallback-2026-07-01"]
FALLBACKS = "default"              # a classifier-declined request is retried server-side on another model
MAX_MODEL_CALLS = 6                # per user turn
TOOL_CALL_LIMIT = 8                # per user turn
TIMEOUT_S = 120.0
MAX_RETRIES = 2                    # the SDK's own retries; no extra retry loop here

# Dollars per million tokens: (input, output, cache read, 5-minute cache write). claude-opus-5-5 is the
# chat model; claude-opus-5 and claude-opus-4-8 are where a declined request may be retried
# (fallbacks="default"). An unknown model is priced at the dearest row, so cost is never understated.
PRICES = {
    "claude-opus-5-5": (4.0, 20.0, 0.20, 5.0),
    "claude-opus-5": (5.0, 25.0, 0.50, 6.25),
    "claude-opus-4-8": (5.0, 25.0, 0.50, 6.25),
}
DEAREST = (5.0, 25.0, 0.50, 6.25)
# Characters of request JSON per token, for the reservation. Measured live on 2026-12-04: the system
# prompt plus the tool definitions (5,910 characters) were 2,352 tokens, 2.51 characters per token.
# 2.0 counts 25% more tokens than that, as a margin.
CHARS_PER_TOKEN = 2.0

STATUSES = ("answered", "refused_input", "blocked_reply", "budget_exhausted", "tool_limit",
            "model_refused", "truncated", "error")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")

BRAIN_PROMPT = """\
You are Distillery, a news-screening assistant. You help the user see which financial news headlines
mattered for the stocks they follow, and why each one was labelled as it was.

The news is a fixed historical corpus of headlines from 2009-07-21 to 2020-06-11. It is replayed as of
a date given in the user's messages as "[Today is YYYY-MM-DD.]": treat that date as today, so "this
week" or "last month" count back from it. Never use news dated after it. There is no price data.

Each headline has three labels: category, materiality (low, medium or high) and direction (bull, bear
or neutral). A small trained model labels every headline and the teacher LLM relabels the ones it is
unsure of. Items marked flagged kept the small model's label because the LLM was not used or failed.

How to work:
- For "what happened", "what mattered" or "what's new" questions, call build_digest. Leave out tickers
  to use the user's saved watchlist. Pick the date range from the question and today's date; if no
  period is given, use the 30 days up to today.
- For follow-ups use explain_rating (why a headline got its labels), find_similar (earlier headlines
  like it; pass before= today's date), changes_since_last (what changed since the previous digest)
  and get_digest. Do not rebuild a digest just to answer a follow-up about it.
- If a tool returns an error, tell the user briefly in plain words what went wrong and what they can
  ask instead. Do not retry the same call with the same arguments.
- Answer in a few short sentences or a short list: the most material headlines first, each with its
  labels and its id. The full digest table is shown to the user next to your reply, so do not list
  every item."""


# ------------------------------------------------------------------------------------ client

def make_client():
    """An Anthropic client for the chat, or None when no API key is configured.

    Reads ANTHROPIC_API_KEY from the environment or the project's git-ignored .env, like llm.py."""
    llm.load_dotenv()
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        return None
    import anthropic

    return anthropic.Anthropic(timeout=TIMEOUT_S, max_retries=MAX_RETRIES)


def request_params(messages: list) -> dict:
    """The exact request for one chat-model call (spec section 3). The system prompt never changes."""
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": [{"type": "text", "text": BRAIN_PROMPT + "\n\n" + SYSTEM_RULES,
                    "cache_control": {"type": "ephemeral"}}],
        "tools": TOOLS,
        "messages": messages,
        "output_config": {"effort": EFFORT},
        "betas": BETAS,
        "fallbacks": FALLBACKS,
    }


# ------------------------------------------------------------------------------------- money

def reservation_usd(params: dict) -> float:
    """The most one call with these params can cost: every input token billed as a cache write at the
    dearest rate, plus max_tokens of output at the dearest rate, for each attempt. With fallbacks on
    there can be two attempts in one call (a declined one, billed for what it streamed, and the
    fallback), so the cap holds even then."""
    chars = len(json.dumps({k: params[k] for k in ("system", "tools", "messages")}, default=str))
    tokens_in = math.ceil(chars / CHARS_PER_TOKEN)
    attempts = 2 if params.get("fallbacks") else 1
    return round(attempts * (tokens_in * DEAREST[3] + params["max_tokens"] * DEAREST[1]) / 1e6, 6)


def _tokens(u) -> tuple[int, int, int, int]:
    g = (lambda k: int(_get(u, k) or 0))
    return g("input_tokens"), g("output_tokens"), g("cache_read_input_tokens"), g("cache_creation_input_tokens")


def call_cost(usage, model: str | None) -> tuple[float, dict]:
    """Dollars for one API call, and its token counts. usage.iterations, when present, lists every
    attempt (a declined attempt and the fallback that answered) with its own model, and is the
    per-attempt billing record; otherwise the top-level usage is the only attempt."""
    iterations = _get(usage, "iterations") or []
    attempts = [(_get(it, "model") or model, _tokens(it)) for it in iterations] or [(model, _tokens(usage))]
    total, counts = 0.0, [0, 0, 0, 0]
    for m, (inp, out, read, write) in attempts:
        p_in, p_out, p_read, p_write = PRICES.get(m or "", DEAREST)
        total += (inp * p_in + out * p_out + read * p_read + write * p_write) / 1e6
        counts = [a + b for a, b in zip(counts, (inp, out, read, write))]
    return total, dict(zip(("input_tokens", "output_tokens", "cache_read_input_tokens",
                            "cache_creation_input_tokens"), counts))


# ----------------------------------------------------------------------------------- helpers

def _get(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _plain(obj):
    """A content block (SDK object, dict or test stand-in) as plain JSON-safe data, unchanged in
    meaning, so the state can be stored and the block sent back exactly as the API returned it."""
    if hasattr(obj, "to_dict"):
        return obj.to_dict(mode="json")
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if hasattr(obj, "__dict__"):
        return {k: _plain(v) for k, v in vars(obj).items()}
    return obj


def echo_content(content: list[dict]) -> list[dict]:
    """The assistant content as it must be sent back. Unchanged, except after a server-side fallback
    mid-output: before the last `fallback` block only text blocks may be echoed (thinking and tool_use
    from the declined attempt are dropped), and the `fallback` block stays exactly where it was.
    Non-streaming responses normally already leave the declined partial out, so this rarely changes
    anything. Tool calls are only ever read from the echoed content, so a dropped one never runs."""
    marks = [i for i, b in enumerate(content) if isinstance(b, dict) and b.get("type") == "fallback"]
    if not marks:
        return content
    last = marks[-1]
    return [b for i, b in enumerate(content)
            if i >= last or (isinstance(b, dict) and b.get("type") in ("text", "fallback"))]


def _result_uids(obj) -> set[str]:
    """Headline ids a tool returned: the values of "uid" fields only. Not every id-shaped string in
    the result, because headline text is untrusted and can quote an id that does not exist."""
    found: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "uid" and isinstance(v, str) and UID_RE.fullmatch(v):
                found.add(v)
            else:
                found |= _result_uids(v)
    elif isinstance(obj, list):
        for v in obj:
            found |= _result_uids(v)
    return found


def _summary(name: str, result: dict) -> str:
    """One line for the action log."""
    if not result.get("ok"):
        return safe_error(result.get("error", "failed"))[:200]
    r = result.get("result")
    if name == "build_digest" and isinstance(r, dict):
        c = r.get("counts", {})
        return (f"digest {r.get('digest_id')}: {c.get('shown', len(r.get('items', [])))} headline(s), "
                f"{c.get('live_llm_calls', 0)} live LLM call(s), {c.get('flagged', 0)} flagged")
    if isinstance(r, list):
        return f"{len(r)} result(s)"
    if r is None:
        return "nothing found"
    return "ok"


def _fresh_state() -> dict:
    return {"messages": [], "known_ids": [], "as_of": None}


def _load_state(state) -> dict | None:
    """A private copy of the caller's state, or None when it is not one this module produced."""
    if state is None:
        return _fresh_state()
    try:
        s = copy.deepcopy(state)
        ok = (isinstance(s, dict) and isinstance(s.get("messages"), list)
              and isinstance(s.get("known_ids"), list) and (s.get("as_of") is None or isinstance(s["as_of"], str))
              and all(isinstance(m, dict) and m.get("role") in ("user", "assistant") for m in s["messages"])
              and (not s["messages"] or s["messages"][-1]["role"] == "assistant"))
        return s if ok else None
    except Exception:
        return None


# --------------------------------------------------------------------------------------- chat

def chat(backend, client, *, user_id: str, session_id: str, message: str,
         state: dict | None = None, as_of: str | None = None) -> dict:
    """One user turn. Returns the dict in docs/chat_brain_spec.md section 1 and never raises."""
    out = {"reply": "", "status": "error", "refusal_kind": None, "issues": [], "tool_calls": [],
           "digest_id": None, "cited_ids": [], "budget": {},
           "usage": {"model_calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
                     "cache_creation_input_tokens": 0, "chat_cost_usd": 0.0},
           "state": state if isinstance(state, dict) else _fresh_state()}
    try:
        _turn(backend, client, user_id, session_id, message, state, as_of, out)
    except Exception as exc:  # last resort: a bug here must not take the app down
        log.exception("chat turn failed")
        out["status"] = "error"
        out["reply"] = f"Something went wrong while answering ({type(exc).__name__}). Please try again."
    try:
        out["budget"] = backend.budget(session_id, user_id)
    except Exception:
        out["budget"] = {}
    out["usage"]["chat_cost_usd"] = round(out["usage"]["chat_cost_usd"], 6)
    return out


def _turn(backend, client, user_id, session_id, message, state, as_of, out) -> None:
    s = _load_state(state)
    if s is None:
        out["state"] = _fresh_state()
        out["reply"] = "This conversation could not be continued. Please start a new chat."
        return
    out["state"] = s

    # The session must exist and belong to this user before anything else happens.
    try:
        backend.budget(session_id, user_id)
    except BackendError as exc:
        out["reply"] = safe_error(exc)
        return

    st = backend.status()
    if as_of is None:
        as_of = st["last_date"]
    if not isinstance(as_of, str) or not _DATE_RE.fullmatch(as_of):
        out["reply"] = "The replay date must be given as YYYY-MM-DD."
        return
    if not st["first_date"] <= as_of <= st["last_date"]:
        out["reply"] = (f"The replay date must be inside the news corpus, {st['first_date']} to "
                        f"{st['last_date']}.")
        return

    text = message if isinstance(message, str) else ""
    prefix = f"[Today is {as_of}.] " if as_of != s["as_of"] else ""
    user_msg = {"role": "user", "content": prefix + text}
    verdict = check_user_message(text)
    if verdict.kind == "empty":          # the API rejects empty user messages: keep a stand-in
        user_msg["content"] = prefix + "(empty message)"
    elif verdict.kind == "too_long":     # never carry a huge paste into every later request
        user_msg["content"] = prefix + text[:300] + " [... message too long; not answered]"

    def commit_short(reply: str) -> None:
        """Keep only the user's message and the reply shown (no unfinished tool calls)."""
        s["messages"] += [user_msg, {"role": "assistant", "content": reply}]
        s["as_of"] = as_of
        out["reply"] = reply

    # 1. Input check: a refused message costs nothing.
    if not verdict.allowed:
        out["status"], out["refusal_kind"] = "refused_input", verdict.kind
        commit_short(verdict.reply)
        return

    if client is None:
        out["reply"] = "The chat is not configured: no Anthropic API key was found (.env)."
        return

    turn_msgs = [user_msg]
    turn_ids: set[str] = set()
    counter = TurnCounter(limit=TOOL_CALL_LIMIT)
    usage = out["usage"]

    for _ in range(MAX_MODEL_CALLS):
        params = request_params(s["messages"] + turn_msgs)
        reserve = reservation_usd(params)
        if not backend.reserve_chat_spend(session_id, user_id, reserve):
            out["status"] = "budget_exhausted"
            commit_short("There isn't enough left of this session's spending cap to safely make another "
                         "model call. " + _done_so_far(out) + "Start a new session to continue.")
            return

        cost, response, error = 0.0, None, None
        try:
            response = client.beta.messages.create(**params)
            cost, tokens = call_cost(_get(response, "usage"), _get(response, "model") or MODEL)
            usage["model_calls"] += 1
            usage["chat_cost_usd"] += cost
            for k, v in tokens.items():
                usage[k] += v
        except Exception as exc:
            error = _api_error(exc)
        finally:
            # A failed request is not billed; an answered one is billed whatever it said.
            backend.settle_chat_spend(session_id, user_id, reserve, cost)

        if error is not None:
            out["status"] = "error"
            commit_short(error + " " + _done_so_far(out))
            return

        stop = _get(response, "stop_reason")
        content = echo_content([_plain(b) for b in (_get(response, "content") or [])])

        if stop == "tool_use":
            uses = [b for b in content if b.get("type") == "tool_use"]
            if not uses:
                out["status"] = "error"
                commit_short("The model asked for a tool but sent no tool call. Please try again.")
                return
            results, hit_limit = [], False
            for b in uses:
                name = b.get("name", "")
                args = b.get("input") if isinstance(b.get("input"), dict) else {}
                was_full = counter.used >= counter.limit
                r = run_tool(backend, name, args, user_id=user_id, session_id=session_id, turn=counter)
                hit_limit = hit_limit or was_full
                turn_ids |= _result_uids(r.get("result"))
                out["tool_calls"].append({"tool": name, "ok": r["ok"], "ms": counter.log[-1]["ms"],
                                          "summary": _summary(name, r)})
                if name == "build_digest" and r["ok"] and isinstance(r.get("result"), dict):
                    out["digest_id"] = r["result"].get("digest_id")
                results.append(tool_result_block(b.get("id", ""), r))
            if hit_limit:
                out["status"] = "tool_limit"
                commit_short(f"I reached the limit of {TOOL_CALL_LIMIT} tool calls for one message. "
                             + _done_so_far(out) + "Please ask a narrower question.")
                return
            turn_msgs += [{"role": "assistant", "content": content}, {"role": "user", "content": results}]
            continue

        if stop == "end_turn":
            raw = "\n\n".join(b.get("text", "") for b in content if b.get("type") == "text").strip()
            known = set(s["known_ids"]) | turn_ids
            checked = check_reply(raw, known)
            out["issues"] = list(checked.issues)
            if checked.ok:
                out["status"] = "answered"
                s["messages"] += turn_msgs + [{"role": "assistant", "content": content}]
                s["known_ids"] = sorted(known)
                s["as_of"] = as_of
                out["reply"] = checked.text
                out["cited_ids"] = sorted(set(UID_RE.findall(checked.text)))
            else:
                out["status"] = "blocked_reply"
                commit_short(checked.text)
            return

        if stop == "refusal":
            out["status"] = "model_refused"
            commit_short("Sorry, I can't help with that request. I can build a digest for your watchlist, "
                         "explain a rating, or find similar past headlines.")
            return

        if stop == "max_tokens":
            out["status"] = "truncated"
            commit_short("My answer was too long and got cut off. " + _done_so_far(out)
                         + "Please ask about fewer tickers or a shorter period.")
            return

        out["status"] = "error"
        commit_short(f"The model stopped unexpectedly ({safe_error(stop)}). Please try again.")
        return

    out["status"] = "tool_limit"
    commit_short(f"I reached the limit of {MAX_MODEL_CALLS} model calls for one message. "
                 + _done_so_far(out) + "Please ask a narrower question.")


def _done_so_far(out: dict) -> str:
    if not out["tool_calls"]:
        return ""
    steps = "; ".join(f"{t['tool']} ({'ok' if t['ok'] else 'failed'})" for t in out["tool_calls"])
    extra = " The digest I built is in the table." if out["digest_id"] is not None else ""
    return f"Done so far: {steps}.{extra} "


def _api_error(exc: Exception) -> str:
    """A safe message for a failed API call (the SDK has already retried twice)."""
    try:
        import anthropic
    except ImportError:  # pragma: no cover
        anthropic = None
    if anthropic is not None:
        if isinstance(exc, anthropic.APITimeoutError):
            return "The model took too long to answer."
        if isinstance(exc, anthropic.RateLimitError):
            return "The model is busy right now (rate limited); please try again in a minute."
        if isinstance(exc, anthropic.AuthenticationError):
            return "The API key was rejected."
        if isinstance(exc, anthropic.APIStatusError):
            return safe_error(f"The model service returned an error ({exc.status_code}).")
        if isinstance(exc, anthropic.APIConnectionError):
            return "Could not reach the model service (no connection)."
    log.exception("chat model call failed", exc_info=exc)
    return f"The model call failed unexpectedly ({type(exc).__name__})."
