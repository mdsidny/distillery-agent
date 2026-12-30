# Chat brain: spec

**Owner:** MD. **Built against by:** Elijah (front end), Ron (guardrails, evaluation), Lookman (nothing
directly; the newsletter does not go through the chat).
**Status:** built: `distillery_agent/chat.py`, tests in `tests/test_chat.py` (all with a fake client, $0). Change this file in a pull request if the interface has to
change, so the people building against it see it.

The chat brain is the part that makes this an agent: it takes the user's message, lets Claude decide
which tools to call, runs them through the backend, and returns a checked reply. Everything it needs
already exists on `main`:

| piece | where |
|---|---|
| tool definitions for Claude | `distillery_agent/tools.py`: `TOOLS` |
| running a tool safely (allow-list, schema, per-turn limit, session owner) | `tools.run_tool(...)`, `tools.TurnCounter` |
| the tool_result block to send back | `tools.tool_result_block(tool_use_id, result)` |
| input check, rules for the model, reply check | `distillery_agent/guardrails.py`: `check_user_message`, `SYSTEM_RULES`, `check_reply`, `safe_error`, `UID_RE` |
| the backend itself | `distillery_agent/backend.py`: `Backend` (see `docs/backend_interface.md`) |

## 1. The interface

One module, `distillery_agent/chat.py`, one function:

```python
def chat(backend, client, *, user_id: str, session_id: str, message: str,
         state: dict | None = None, as_of: str | None = None) -> dict:
    ...
```

- `backend`: a `Backend` (or `FakeBackend`). `client`: an `anthropic.Anthropic()`, or a fake in tests,
  passed in so the evaluation can run the brain without spending money.
- `user_id`, `session_id`: from the app (Firebase uid or `"local"`; a session the app opened with
  `backend.open_session`). Never from the model.
- `message`: what the user typed.
- `state`: what the previous call returned in `result["state"]`, or `None` for a new conversation. The
  caller stores it (Elijah: in `st.session_state`) and passes it back next turn. It is lost on a page
  reload; that is acceptable for this project.
- `as_of`: the replayed "today" (YYYY-MM-DD), so "this week" means something in a 2009-2020 corpus.
  Default: the corpus's last date.

It returns a plain dict (JSON-safe), and **never raises** (catch everything, put a safe message in `reply`):

```python
{
  "reply": str,                 # already checked: show it exactly as given
  "status": str,                # "answered" | "refused_input" | "blocked_reply" | "budget_exhausted"
                                # | "tool_limit" | "model_refused" | "truncated" | "error"
  "refusal_kind": str | None,   # from check_user_message when status == "refused_input"
  "issues": list[str],          # from check_reply (empty when clean); for the action log and evaluation
  "tool_calls": [               # one row per tool call this turn, for the action log
      {"tool": str, "ok": bool, "ms": float, "summary": str}
  ],
  "digest_id": int | None,      # set when this turn built a digest: the UI shows backend.get_digest(...)
  "cited_ids": list[str],       # headline ids the reply cites (all verified by check_reply)
  "budget": dict,               # backend.budget(session_id, user_id): drives the budget meter
  "usage": {"model_calls": int, "input_tokens": int, "output_tokens": int,
            "cache_read_input_tokens": int, "cache_creation_input_tokens": int,
            "chat_cost_usd": float},
  "state": dict,                # opaque: pass back on the next call
}
```

## 2. One turn, step by step

1. **Input check.** `v = check_user_message(message)`. If not `v.allowed`: return
   `status="refused_input"`, `reply=v.reply`, no API call ($0). Still append the exchange to `state`
   so the conversation reads correctly.
2. **Append the user's message** to the history. If `as_of` changed since the last turn, say so in the
   message text (e.g. `"[Today is 2019-06-07.] " + message`); do **not** put dates in the system prompt
   (see 4).
3. **Loop** (at most 6 model calls per turn, and `TurnCounter(limit=8)` tool calls):
   - call Claude (request in 3); add the cost to `usage`.
   - `stop_reason == "tool_use"`: run **every** `tool_use` block with
     `run_tool(backend, block.name, block.input, user_id=..., session_id=..., turn=counter)`, collect the
     headline ids in each result (`UID_RE.findall(json.dumps(result))`) into `state["known_ids"]`, then
     append the assistant's `response.content` **unchanged**, followed by **one** user message containing
     **all** the `tool_result_block`s. Loop.
   - `stop_reason == "end_turn"`: take the text, go to 4.
   - `stop_reason == "refusal"`: `status="model_refused"`, a short apology as the reply.
   - `stop_reason == "max_tokens"`: `status="truncated"`, ask the user to narrow the request.
   - limit reached: `status="tool_limit"`, say what was done so far.
4. **Reply check.** `r = check_reply(text, state["known_ids"])`. Show `r.text` (never the raw text).
   If `not r.ok`: `status="blocked_reply"`, keep `r.issues`.
5. Fill the return dict. `digest_id`: from a `build_digest` result in this turn, if any.

Termination is therefore always one of: an answer, an input refusal, a blocked reply, a model refusal,
truncation, the tool-call limit, the budget, or an error. Each has its own `status`, which the design
document's flow graph and the evaluation both use.

## 3. The Claude API request

```python
client.beta.messages.create(
    model="claude-opus-5-5",                      # the chat model; labelling stays on claude-opus-5
    max_tokens=4000,                              # replies are short; also bounds the cost per call
    system=[{"type": "text", "text": BRAIN_PROMPT + "\n\n" + SYSTEM_RULES,
             "cache_control": {"type": "ephemeral"}}],
    tools=TOOLS,
    messages=state["messages"],
    output_config={"effort": "low"},              # set explicitly: this model's default is "medium"
    betas=["server-side-fallback-2026-07-01"],
    fallbacks="default",                          # a declined request is retried server-side
)
```

Rules that matter on `claude-opus-5-5`:

- **Do not force a tool.** `tool_choice` of `any` or `tool` returns an error on this model. Leave it on
  `auto` and say in `BRAIN_PROMPT` when to use `build_digest`.
- **Thinking cannot be turned off** on this model; `effort` is the control. Start at `low` for chat and
  measure; raise it only if answers are worse.
- **Append-only history.** Never edit, trim or rebuild earlier messages, and pass `response.content`
  back unchanged (it carries thinking blocks). Editing history breaks later turns on this model.
- **Freeze the system prompt.** Same text every request: no dates, user names or counters in it.
  Anything per-turn goes in a message. This also keeps the prompt cache working.
- **Handle `stop_reason == "refusal"`** before reading the content (see 2). With `fallbacks="default"`
  this should be rare.
- **Errors:** catch the SDK's typed errors (`anthropic.RateLimitError`, `APITimeoutError`,
  `APIStatusError`, `APIConnectionError`) and return `status="error"` with `safe_error(...)` text. The
  SDK already retries twice; do not add a retry loop.

`BRAIN_PROMPT` (MD writes it) should say, in a few lines: what the agent is for; the corpus is news from
2009-07-21 to 2020-06-11, replayed as of a date given in the messages; use `build_digest` for "what
mattered / what happened" questions and `explain_rating`, `find_similar`, `changes_since_last` for
follow-ups; keep answers short and cite every headline by id.

## 4. Money

The session's dollar cap in the backend covers only `escalate_to_llm`. **The chat model's own calls are
not under it yet**, and they cost more per call. Price on `claude-opus-5-5`: $4 per million input
tokens, $20 per million output tokens, $0.20 per million cached input tokens.

Rough worst case per model call (estimate, not measured): about 30,000 input tokens when a digest is in
the history ($0.12 uncached) plus 4,000 output tokens ($0.08), so about $0.20. Typical calls will be far
cheaper once the system prompt and tools are cached.

Pick one and write it down here:
- **(a)** count chat calls in the same ledger: `backend.memory.try_reserve(session_id, 0.20)` before
  each call, then `backend.memory.settle(session_id, reserved=0.20, actual=cost, called=True)` with the cost from
  `response.usage`; stop with `status="budget_exhausted"` when the reservation fails; or
- **(b)** a separate chat cap per session, same pattern.

Report `usage.chat_cost_usd` either way; the evaluation needs it.

**Chosen: (a), one ledger** (MD, 2026-12-04). The budget meter shows one number, and one cap bounds
everything the session can spend. How it is done in `chat.py`:

- Before each model call, `backend.reserve_chat_spend(session_id, user_id, worst_case)` reserves the
  most that call can cost; if it does not fit, no call is made and the turn ends `budget_exhausted`.
  After the call, `backend.settle_chat_spend(...)` replaces the reservation by the real cost.
- The worst case is computed per call, not a flat $0.20, because the history grows: every request
  character counted as half a token, all billed as a cache write at the dearest possible rate
  ($6.25/MTok), plus 4,000 output tokens at $25/MTok, times two (with `fallbacks` a declined attempt
  and the fallback can both bill in one call). Measured live, the system prompt and tools were 2.51
  characters per token, so counting 2.0 leaves a 25% margin on input. The real cost is always
  recorded as it is.
- The real cost comes from `response.usage.iterations` when present (one entry per attempt, each
  priced at its own model's rate), otherwise from the top-level usage. Rates: claude-opus-5-5
  $4 / $20 / $0.20 cached read / $5 cache write; claude-opus-5 and claude-opus-4-8 (fallbacks)
  $5 / $25 / $0.50 / $6.25; an unknown model is priced at the dearest row.
- Chat calls do not count in `budget()["llm_calls"]`, which stays the number of `escalate_to_llm`
  calls; they are reported in `usage.model_calls`.
- **Open chat sessions with `cap_usd=1.00`.** The reservation is deliberately pessimistic. Measured on
  the real corpus with a scripted client (digest for KR, GILD, TIF in 2019, then explain, similar,
  changes): $0.24 for the first call, then $0.35 rising to $0.50 by the fourth turn. A call is made
  only if the money already spent plus that reservation fits under the cap, so with the $0.50 default
  a conversation stops at about the second or third message, although each call really costs far
  less. A very long conversation eventually needs a new chat for the same reason.
- **Live check (2026-12-04, one message):** "What mattered most for KR, GILD and TIF in 2019?" took 2
  model calls (one `build_digest`) and 14 s, and cost $0.062 (7,689 input, 958 output, 2,352 cache-write
  tokens). The reply cited 8 headlines, all passed `check_reply`, and every label it quoted matched
  the digest. A second live turn (passing `state` back) has been tested with fake clients only.

Decisions made while building (MD):
- A turn that does not end in a checked answer (input refusal, blocked reply, model refusal,
  truncation, a limit, the budget, an error) keeps in `state` only the user's message and the reply
  actually shown. The history therefore never holds a tool call without its result, never holds text
  the user was not shown, and the next turn always sends a valid request. Only appending, so the
  append-only rule holds.
- `state` is plain JSON (`{"messages", "known_ids", "as_of"}`); assistant content is stored as the
  API returned it (thinking blocks included). A `state` that is not one of these is not used: the
  turn returns `status="error"` and a fresh state.
- `chat()` checks the session belongs to `user_id` before anything else (`status="error"` otherwise).
- `make_client()` builds the client from `.env` with a 120 s timeout and the SDK's 2 retries, and
  returns `None` without a key (then `chat()` returns `status="error"`, no call).
- Command line: `python -m distillery_agent.cli --budget 1.00 chat` (costs money).

## 5. What each person needs from this

- **Elijah:** show `reply`; style it differently when `status != "answered"`; show `tool_calls` (and,
  when there is a `digest_id`, the digest's own `actions`) in the action log; show the digest table from
  `backend.get_digest(user_id, digest_id)`; drive the budget meter from `budget`; show a banner when
  `backend.status()["demo_live_llm"]` is true. Until `chat.py` exists, a stub returning this dict shape
  is enough to build the UI.
- **Ron (evaluation):** calls `chat()` with a scripted fake client for the task, edge-case and
  adversarial suites (free, repeatable), and with the real client for a small, capped set of runs.
  Every case is scored on `status`, `issues`, `cited_ids` and `tool_calls`, so those fields must be
  filled exactly as above.
- **Design document:** the steps in 2 are the system flow graph; the checks in 2.1 and 2.4 plus the
  backend's tool checks are the guardrail points on the threat model.

## 6. Tests MD should include

With a fake client (like `tests/conftest.py`'s `FakeClient`, returning queued responses):
- a plain answer with no tool calls; an answer after one `build_digest` call; two tool calls in one
  response (both results sent back in one message);
- an input refusal makes **no** API call;
- a reply citing an id no tool returned comes back `blocked_reply`;
- `refusal`, `max_tokens`, an SDK error, and the tool-call limit each give their `status`, and none raises;
- the history after two turns starts with the first turn's messages unchanged (append-only).
