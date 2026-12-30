# Backend interface (MD)

Everything the front end (Elijah), the newsletter and login (Lookman), and the orchestrator and
guardrails need from the backend. One object, plain JSON-safe return values.

```python
from distillery_agent.backend import Backend, BackendError
# no model or data yet? same methods, canned data:
# from distillery_agent.fake_backend import FakeBackend as Backend

backend = Backend()                      # opens the store and memory; the model loads on first use (~3 s)
```

Every method raises `BackendError` when something goes wrong, and nothing else: bad input, a missing
model file, a locked database, even an unexpected bug. Its message is safe to show the user, so catch
`BackendError`, show the message, and carry on. Unexpected errors are also logged with their traceback
(Python logger `distillery_agent`). `status()["model_files_present"]` tells the UI up front whether the
model is installed.

## Login and user memory

The backend never sees passwords or tokens. **Verify the Firebase ID token first, then pass the uid.**
`distillery_agent/auth.py` does this for the front end: `FirebaseAuth.from_env().sign_in(email, password)`
returns a `SignedIn(uid, email, email_verified)` whose uid comes from a verified token. Without Firebase
settings in `.env`, the front end keeps the typed user id (default `"local"`).

| method | returns |
|---|---|
| `login(user_id, email=None)` | user dict; creates the user on first login |
| `get_user(user_id)` | `{user_id, created_at, last_seen, email, preferences, watchlist}` or `None` |
| `delete_user(user_id)` | removes the user's watchlist, preferences, digests and history |
| `get_watchlist(user_id)` / `set_watchlist(user_id, tickers)` | sorted ticker list; unknown tickers are refused |
| `get_preferences(user_id)` / `set_preferences(user_id, changes)` | the merged preferences |
| `ticker_coverage(tickers)` | `[{ticker, known, headlines, first, last}]`: show this in the watchlist editor |
| `busiest_tickers(n, start, end)` | tickers with the most news: good demo watchlists |

User IDs: 1-128 characters of letters, digits and `_ . : @ -` (Firebase uids fit).

Preferences (all optional):

| key | values | default |
|---|---|---|
| `min_materiality` | `low` / `medium` / `high` | `low` |
| `categories` | list from the 10 categories; empty = all | `[]` |
| `directions` | list from `bull` / `bear` / `neutral`; empty = all | `[]` |
| `max_items` | 1-500 | 50 |
| `include_flagged` | bool | `true` |
| `newsletter` | bool: opted in to the emailed newsletter | `false` |
| `newsletter_days` | 1-31: days of news per newsletter | 7 |

**The corpus is sparse.** It is a 43,296-headline sample of FNSPID (2009-07-21 to 2020-06-11, 5,223
tickers). Most tickers have only a few headlines, and AAPL has 8. For demos use `busiest_tickers`, e.g.
KR, GILD, TIF, INTC, JPM, SLV over a full year.

## Budget

| method | returns |
|---|---|
| `open_session(session_id, user_id, cap_usd=0.50)` | `{session_id, user_id, cap_usd, spent_usd, llm_calls, remaining_usd}` |
| `budget(session_id, user_id=None)` | same: drive the budget meter from this (pass `user_id` to check ownership) |

The cap is fixed the first time a session is opened. Nothing a user types can raise it. **A session
belongs to the user who opened it:** opening the same session id for another user, or using it in
`build_digest` / `escalate_to_llm` / `budget` with another user's id, is refused. Use a fresh session id
per user (for example the Streamlit session id plus the Firebase uid). Session ids starting with
`newsletter:` are reserved for the newsletter. Before every live
LLM call the worst case that call can cost (about $0.028) is reserved, so the cap is never exceeded.

The chat brain's own model calls go on the same ledger, through two methods it calls for you:
`reserve_chat_spend(session_id, user_id, amount_usd)` (False when it does not fit) and
`settle_chat_spend(session_id, user_id, reserved_usd, actual_usd)` (returns the budget). They do not
change `llm_calls`. Open chat sessions with `cap_usd=1.00` (see `docs/chat_brain_spec.md`, section 4).

## The digest (what a chat request normally calls)

`build_digest(user_id, session_id, tickers, start, end, preferences=None, max_llm_calls=25)`
(`tickers=None` uses the saved watchlist; dates are `YYYY-MM-DD`)

```json
{
  "digest_id": 3, "created_at": "...", "user_id": "...", "tickers": ["GILD", "KR"],
  "start": "2019-01-01", "end": "2019-12-31",
  "items": [ {
      "uid": "hcb85ec1ece270436", "ticker": "TIF", "published": "2019-06-04",
      "published_at": "2019-06-04T00:00:00Z", "title": "...", "url": "...", "publisher": "...",
      "labels": {"category": "earnings", "materiality": "high", "direction": "bear"},
      "confidence": {"category": 0.64, "materiality": 0.85, "direction": 0.99},
      "min_confidence": 0.64,
      "source": "student",
      "flagged": false, "rank": 1, "note": "new"
  } ],
  "counts": {"fetched": 23, "matching_in_range": 23, "truncated": 0, "unsure": 9, "escalated_ok": 9,
             "live_llm_calls": 0, "flagged": 0, "shown": 23, "hidden_by_preferences": 0},
  "cost_usd": 0.0,
  "stopped_reason": "complete",
  "actions": [ {"tool": "fetch_headlines", "detail": "23 headline(s)", "ms": 2.7, "cost_usd": 0.0} ]
}
```

- `source`: `student` (confident), `llm` (live answer), `llm_cache` (answer already paid for),
  `student_uncertain` (wanted the LLM; budget or call limit said no), or `student_llm_failed` (LLM
  tried and failed). The last two are always `flagged: true`.
- `confidence` is always the student's calibrated confidence, even when the LLM's label replaced its own.
- Items are ranked by materiality (high first), with flagged items last within a tier, then newest first.
- `stopped_reason`: `complete`, `budget_exhausted` or `call_limit`.
- `actions` is the live action log: one row per step, with time and cost.
- `note` starts with `new` for headlines this user has not been shown before.

## Follow-ups

| method | returns |
|---|---|
| `get_digest(user_id, digest_id=None)` | a saved digest (latest by default) or `None` |
| `list_digests(user_id, limit=20)` | digest summaries, newest first |
| `changes_since_last(user_id)` | `{status, new, dropped, relabelled}` comparing the last two digests |
| `explain(user_id, uid)` | `{headline, student, cutoff, in_latest_digest, precedents}`: why a headline got its labels |

## The four tools from the proposal

| method | returns |
|---|---|
| `fetch_headlines(tickers, start, end, limit=None)` | `[{uid, ticker, published, published_at, title, url, publisher}]`, newest first |
| `classify_headlines(uids)` | `[{uid, labels, confidence, min_confidence}]` (calibrated) |
| `escalate_to_llm(uid, session_id, user_id=None)` | `{uid, ok, labels, source, cost_usd, latency_ms, error, attempted}` |
| `find_similar(text=None, uid=None, k=5, before=None)` | `[{...headline, similarity, labels}]`; `before` excludes later news |

## Demo mode: showing live Claude calls

By default every corpus headline already has the teacher's paid-for answer in the cache, so unsure
headlines show `source: "llm_cache"` and a digest costs $0. That is right for normal use, but the demo
never shows the escalation actually happening. Demo mode ignores the teacher's stored answers so unsure
headlines really go to `claude-opus-5`:

- in code: `Backend(reuse_teacher_labels=False)`
- or on the command line: `python -m distillery_agent.cli --live-demo digest ...`

There is deliberately no `.env` or environment switch, so a setting left on after a demo can never
make later digests spend money unnoticed. **UI: when `status()["demo_live_llm"]` is true, show a
visible banner** such as "Demo mode: live Claude calls cost money".

**Demo mode spends real money on the API key's account**: about $0.012 for the first call, then about
$0.002 each, always under the session cap. A 3-ticker, 1-year digest has about 9 unsure headlines,
about $0.02. Answers paid for live are cached, so **rehearsing caches them and the real demo will then
show cache hits**. For the real demo, use a fresh memory database (`DISTILLERY_MEMORY_DB=data/demo.sqlite`)
or a date range you did not rehearse with. `status()["demo_live_llm"]` shows which mode is on.

## Newsletter support (data only; the email, template and scheduler are Lookman's)

| method | returns |
|---|---|
| `newsletter_subscribers()` | `[{user_id, email, watchlist, newsletter_days}]`: opted in, with an email and a watchlist |
| `build_newsletter(user_id, as_of=None, days=None)` | a digest-shaped dict for the newsletter (below) |
| `mark_newsletter_sent(user_id, newsletter)` | call after the email has really gone out; returns a log id |
| `last_newsletter(user_id)` | `{newsletter_id, as_of, start, end, sent_at, email, uids}` or `None` |

`build_newsletter` uses the user's watchlist and preferences and covers the `days` up to and including
`as_of`. **The news is historical** (the corpus ends on 2020-06-11), so "today's news" is a replayed date:
`as_of` defaults to the last date in the corpus, and a real date like 2026-12-04 is refused as outside
the corpus. The newsletter app should keep its own "current replay date" and pass it in. It returns the
digest fields (`items`, `counts`, …) plus `email`, `as_of`, `days`, `opted_in`, `disclaimer`, and on
each item `in_previous_newsletter`. It **never calls the LLM** (it runs unattended, so it costs $0 in
any mode) and is not saved as a chat digest. Sending email, the template, confirming addresses and
scheduling are not in the backend.

## For the orchestrator

`distillery_agent/tools.py` has `TOOLS`, the tool definitions to pass to `messages.create`, and
`run_tool(backend, name, input, user_id=..., session_id=..., turn=TurnCounter(limit=8))`. It returns
`{"ok": true, "result": ...}` or `{"ok": false, "error": "..."}` and never raises for bad model output.
`tool_result_block(tool_use_id, result)` builds the reply block. The app supplies `user_id` and
`session_id`; the model cannot.

Already enforced in the backend (the guardrails owner can rely on these and test them):
no exception ever escapes `run_tool` (it always returns `ok: false` with a message), sessions
checked against the user, tool allow-list, argument schema and range checks, unknown tickers and out-of-range dates refused with
a reason, per-turn tool-call limit, per-digest live-call limit, per-session dollar cap, LLM timeout
(30 s, 2 SDK retries), LLM failure keeps the student label flagged, LLM output accepted only as three
labels from the allowed sets, and headline text sent to the LLM only as the user-turn data under the
fixed system prompt and JSON schema.

Not in the backend (guardrails / orchestrator side): refusing trade-advice requests, the
not-financial-advice notice in replies, system-prompt protection for the chat model, and checking that
headlines the chat model cites exist (use `get_digest` / `fetch_headlines` to check ids).
