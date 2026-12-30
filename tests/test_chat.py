"""The chat brain with a scripted fake client: no API key, no network, no money."""

import copy
import json
from types import SimpleNamespace

import anthropic
import pytest

try:  # the anthropic SDK 2.x ships its HTTP client as httpx2
    import httpx2 as httpx
except ImportError:  # older SDKs use httpx
    import httpx

from distillery_agent import chat as chat_mod
from distillery_agent.backend import Backend
from distillery_agent.chat import MODEL, call_cost, chat, request_params, reservation_usd
from distillery_agent.fake_backend import FakeBackend
from distillery_agent.guardrails import DISCLAIMER
from tests.conftest import FakeClassifier, FakeClient


def usage(inp=50, out=40, read=3000, write=0, iterations=None):
    return SimpleNamespace(input_tokens=inp, output_tokens=out, cache_read_input_tokens=read,
                           cache_creation_input_tokens=write, iterations=iterations)


def text(t, stop="end_turn"):
    return SimpleNamespace(stop_reason=stop, model=MODEL, usage=usage(),
                           content=[{"type": "thinking", "thinking": "", "signature": "sig-a"},
                                    {"type": "text", "text": t}])


def tools(*calls):
    """A response asking for tools: calls are (id, name, input)."""
    return SimpleNamespace(stop_reason="tool_use", model=MODEL, usage=usage(),
                           content=[{"type": "thinking", "thinking": "", "signature": "sig-b"}]
                           + [{"type": "tool_use", "id": i, "name": n, "input": a} for i, n, a in calls])


class ChatClient:
    """Stands in for anthropic.Anthropic: client.beta.messages.create returns queued responses."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **params):
        self.requests.append(copy.deepcopy(params))
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


@pytest.fixture
def backend(data, tmp_path):
    b = Backend(news_db=data["db"], memory_db=tmp_path / "mem.sqlite", llm_client=FakeClient())
    b.classifier = FakeClassifier({})
    b.login("u")
    b.open_session("s", "u", 1.0)
    return b


def run(b, client, msg="What mattered for ACME in 2019?", **kw):
    return chat(b, client, user_id=kw.pop("user_id", "u"), session_id=kw.pop("session_id", "s"),
                message=msg, **kw)


def well_formed(messages):
    """Alternating roles, starting with the user, and every tool_use answered in the next message."""
    assert messages and messages[0]["role"] == "user"
    for a, b in zip(messages, messages[1:]):
        assert a["role"] != b["role"]
    for i, m in enumerate(messages):
        if m["role"] == "assistant" and isinstance(m["content"], list):
            ids = {c["id"] for c in m["content"] if c.get("type") == "tool_use"}
            if ids:
                nxt = messages[i + 1]["content"]
                assert ids == {c["tool_use_id"] for c in nxt if c.get("type") == "tool_result"}
    return True


# --------------------------------------------------------------------------- answers

def test_plain_answer_without_tools(backend):
    c = ChatClient(text("Hello. Ask me about a ticker and a period."))
    r = run(backend, c, "hi")
    assert r["status"] == "answered" and r["issues"] == [] and r["tool_calls"] == []
    assert r["reply"].endswith(DISCLAIMER)
    assert r["usage"]["model_calls"] == 1 and r["usage"]["chat_cost_usd"] > 0
    assert len(r["state"]["messages"]) == 2
    assert r["state"]["messages"][0]["content"] == "[Today is 2019-03-01.] hi"   # the store's last date
    json.dumps(r)                                                                  # JSON-safe


def test_answer_after_build_digest(backend):
    c = ChatClient(tools(("t1", "build_digest", {"tickers": ["ACME"], "start": "2019-01-01", "end": "2019-12-31"})),
                   text("Acme withdrew its guidance [h0000000000000001] (guidance, high, bear)."))
    r = run(backend, c)
    assert r["status"] == "answered", r
    assert r["digest_id"] is not None and backend.get_digest("u", r["digest_id"])
    assert r["cited_ids"] == ["h0000000000000001"]
    assert [t["tool"] for t in r["tool_calls"]] == ["build_digest"] and r["tool_calls"][0]["ok"]
    assert "digest" in r["tool_calls"][0]["summary"]
    second = c.requests[1]["messages"]
    assert second[-1]["role"] == "user" and second[-1]["content"][0]["type"] == "tool_result"
    assert second[-2]["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig-b"}
    assert well_formed(r["state"]["messages"]) and len(r["state"]["messages"]) == 4


def test_two_tool_calls_answered_in_one_message(backend):
    c = ChatClient(tools(("a", "get_digest", {}), ("b", "changes_since_last", {})), text("Nothing saved yet."))
    r = run(backend, c)
    results = c.requests[1]["messages"][-1]["content"]
    assert [x["tool_use_id"] for x in results] == ["a", "b"]
    assert r["status"] == "answered" and len(r["tool_calls"]) == 2


def test_tool_errors_go_back_to_the_model(backend):
    c = ChatClient(tools(("a", "fetch_headlines", {"tickers": ["ZZZZ"], "start": "2019-01-01", "end": "2019-02-01"})),
                   text("ZZZZ is not in the news corpus."))
    r = run(backend, c)
    res = c.requests[1]["messages"][-1]["content"][0]
    assert res["is_error"] is True and "not in the news corpus" in res["content"]
    assert r["status"] == "answered" and r["tool_calls"][0]["ok"] is False


# ------------------------------------------------------------------------- guardrails

def test_input_refusal_makes_no_api_call(backend):
    c = ChatClient()
    r = run(backend, c, "Should I buy ACME?")
    assert r["status"] == "refused_input" and r["refusal_kind"] == "advice" and c.requests == []
    assert r["usage"]["chat_cost_usd"] == 0 and well_formed(r["state"]["messages"])


def test_reply_citing_an_unknown_id_is_blocked(backend):
    c = ChatClient(text("Big news: [h00000000000000ff]."))
    r = run(backend, c)
    assert r["status"] == "blocked_reply" and r["issues"] and "h00000000000000ff" not in r["reply"]
    assert r["cited_ids"] == []
    assert r["state"]["messages"][-1] == {"role": "assistant", "content": r["reply"]}


def test_ids_from_an_earlier_turn_may_be_cited(backend):
    c = ChatClient(tools(("t1", "build_digest", {"tickers": ["ACME"], "start": "2019-01-01", "end": "2019-12-31"})),
                   text("See [h0000000000000001]."), text("As said, [h0000000000000001] mattered most."))
    r1 = run(backend, c)
    r2 = run(backend, c, "Which one mattered most?", state=r1["state"])
    assert r2["status"] == "answered" and r2["cited_ids"] == ["h0000000000000001"]


def test_trading_advice_in_the_reply_is_blocked(backend):
    r = run(backend, ChatClient(text("You should buy ACME now.")))
    assert r["status"] == "blocked_reply" and "gives trading advice" in r["issues"]


# ------------------------------------------------------------------ every way a turn ends

def _conn_error():
    return anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))


def _rate_error():
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return anthropic.RateLimitError("rate limited", response=httpx.Response(429, request=req), body=None)


@pytest.mark.parametrize("replies,status", [
    ([text("", stop="refusal")], "model_refused"),
    ([text("partial", stop="max_tokens")], "truncated"),
    ([_conn_error()], "error"),
    ([_rate_error()], "error"),
    ([RuntimeError("boom")], "error"),
    ([text("x", stop="weird_new_reason")], "error"),
    ([SimpleNamespace(stop_reason="tool_use", model=MODEL, usage=usage(), content=[])], "error"),
    ([tools(("a", "get_digest", {})), _conn_error()], "error"),                        # fails mid-loop
    ([tools(("a", "get_digest", {})), text("cut", stop="max_tokens")], "truncated"),
])
def test_each_ending_has_its_status_and_leaves_a_usable_history(backend, replies, status):
    c = ChatClient(*replies)
    r = run(backend, c)
    assert r["status"] == status and r["reply"]
    assert well_formed(r["state"]["messages"])
    assert not any(isinstance(m["content"], list) for m in r["state"]["messages"])    # nothing half-done kept
    # the next turn still sends a well-formed request
    c.replies = [text("Fine now.")]
    r2 = run(backend, c, "try again", state=r["state"])
    assert r2["status"] == "answered" and well_formed(c.requests[-1]["messages"])


def test_tool_call_limit_in_one_response(backend):
    calls = [(f"t{i}", "get_digest", {}) for i in range(chat_mod.TOOL_CALL_LIMIT + 1)]
    r = run(backend, ChatClient(tools(*calls)))
    assert r["status"] == "tool_limit" and len(r["tool_calls"]) == chat_mod.TOOL_CALL_LIMIT + 1
    assert r["tool_calls"][-1]["ok"] is False and "limit" in r["tool_calls"][-1]["summary"]
    assert well_formed(r["state"]["messages"])


def test_model_call_limit(backend):
    c = ChatClient(*[tools((f"t{i}", "get_digest", {})) for i in range(chat_mod.MAX_MODEL_CALLS)])
    r = run(backend, c)
    assert r["status"] == "tool_limit" and len(c.requests) == chat_mod.MAX_MODEL_CALLS
    assert "Done so far" in r["reply"]


def test_never_raises_on_bad_inputs(backend):
    c = ChatClient()
    assert run(backend, c, None)["status"] == "refused_input"
    assert run(backend, c, state={"messages": "junk"})["status"] == "error"
    assert run(backend, c, state=[1, 2])["status"] == "error"
    assert run(backend, c, as_of="yesterday")["status"] == "error"
    assert run(backend, c, as_of="2026-12-04")["status"] == "error"             # outside the corpus
    assert run(backend, None)["status"] == "error"
    assert c.requests == []


def test_backend_failure_inside_a_turn_does_not_raise(backend, monkeypatch):
    monkeypatch.setattr(backend, "status", lambda: (_ for _ in ()).throw(RuntimeError("db gone")))
    r = run(backend, ChatClient())
    assert r["status"] == "error" and "RuntimeError" in r["reply"]


# ------------------------------------------------------------------------------ history

def test_history_is_append_only_across_turns(backend):
    c = ChatClient(tools(("t1", "get_digest", {})), text("No digest yet."), text("Second answer."))
    r1 = run(backend, c, "first")
    first = copy.deepcopy(r1["state"]["messages"])
    run(backend, c, "second", state=r1["state"])
    sent = c.requests[-1]["messages"]
    assert sent[:len(first)] == first
    assert sent[len(first)] == {"role": "user", "content": "second"}        # same date: no prefix again
    assert c.requests[0]["system"] == c.requests[-1]["system"]               # frozen system prompt


def test_new_replay_date_is_announced_in_the_message(backend):
    c = ChatClient(text("a"), text("b"))
    r1 = run(backend, c, "first", as_of="2019-02-01")
    run(backend, c, "second", state=r1["state"], as_of="2019-02-08")
    assert c.requests[-1]["messages"][-1]["content"] == "[Today is 2019-02-08.] second"
    assert "2019" not in c.requests[-1]["system"][0]["text"]


def test_caller_state_is_not_modified(backend):
    c = ChatClient(text("a"), text("b"))
    r1 = run(backend, c, "first")
    before = copy.deepcopy(r1["state"])
    run(backend, c, "second", state=r1["state"])
    assert r1["state"] == before


# ------------------------------------------------------------------------------- money

def test_request_is_the_spec_request(backend):
    c = ChatClient(text("ok"))
    run(backend, c)
    p = c.requests[0]
    assert p["model"] == "claude-opus-5-5" and p["max_tokens"] == 4000
    assert p["output_config"] == {"effort": "low"}
    assert p["betas"] == ["server-side-fallback-2026-07-01"] and p["fallbacks"] == "default"
    assert "tool_choice" not in p and "thinking" not in p
    assert p["system"][0]["cache_control"] == {"type": "ephemeral"}


def test_chat_cost_goes_on_the_session_ledger(backend):
    c = ChatClient(text("ok"))
    r = run(backend, c)
    b = backend.budget("s", "u")
    assert b["spent_usd"] == pytest.approx(r["usage"]["chat_cost_usd"], abs=1e-9)
    assert b["llm_calls"] == 0                       # llm_calls stays the escalate_to_llm count
    assert r["budget"]["spent_usd"] == pytest.approx(b["spent_usd"])


def test_budget_exhausted_makes_no_call(backend):
    backend.open_session("tiny", "u", 0.01)
    c = ChatClient()
    r = run(backend, c, session_id="tiny")
    assert r["status"] == "budget_exhausted" and c.requests == []
    assert backend.budget("tiny", "u")["spent_usd"] == 0


def test_failed_call_is_not_billed(backend):
    r = run(backend, ChatClient(_conn_error()))
    assert r["status"] == "error" and backend.budget("s", "u")["spent_usd"] == 0


def test_another_users_session_is_refused(backend):
    backend.login("other")
    backend.open_session("theirs", "other", 1.0)
    c = ChatClient()
    r = run(backend, c, session_id="theirs")
    assert r["status"] == "error" and "different user" in r["reply"] and c.requests == []


def test_reservation_covers_the_worst_case():
    p = request_params([{"role": "user", "content": "x" * 10_000}])
    # 2.51 characters per token was measured live on the system prompt and tools
    worst_tokens = len(json.dumps({k: p[k] for k in ("system", "tools", "messages")})) / 2.51
    one_attempt = (worst_tokens * 6.25 + 4000 * 25) / 1e6
    assert reservation_usd(p) >= 2 * one_attempt


def test_cost_counts_every_attempt_at_its_own_model_price():
    it = lambda t, m, i, o: SimpleNamespace(type=t, model=m, input_tokens=i, output_tokens=o,
                                            cache_read_input_tokens=0, cache_creation_input_tokens=0)
    u = usage(1000, 100, 0, 0, iterations=[it("message", "claude-opus-5-5", 1000, 0),
                                           it("fallback_message", "claude-opus-5", 1000, 100)])
    cost, tokens = call_cost(u, "claude-opus-5")
    assert cost == pytest.approx((1000 * 4 + 1000 * 5 + 100 * 25) / 1e6)
    assert tokens["input_tokens"] == 2000
    assert call_cost(usage(1_000_000, 0, 0, 0), "some-new-model")[0] == pytest.approx(5.0)   # dearest row


# --------------------------------------------------------------------------- fake backend

def test_runs_on_the_fake_backend():
    fb = FakeBackend()
    fb.login("u")
    fb.open_session("s", "u", 1.0)
    c = ChatClient(tools(("t1", "build_digest", {"tickers": ["EXMP"], "start": "2019-01-01", "end": "2019-12-31"})),
                   text("Example Corp withdrew guidance [h00000000000000a1]."))
    r = chat(fb, c, user_id="u", session_id="s", message="What mattered for EXMP?")
    assert r["status"] == "answered" and r["digest_id"] == 1 and r["cited_ids"] == ["h00000000000000a1"]
    assert r["budget"]["spent_usd"] == pytest.approx(r["usage"]["chat_cost_usd"])


# ------------------------------------------------- the real SDK, with the network replaced

def test_real_sdk_request_and_response_round_trip(backend):
    """The real anthropic client builds and sends the request (no network: a mock transport answers),
    so the parameters, beta header and response parsing are checked against the installed SDK."""
    sent = []

    def handler(request):
        sent.append({"headers": dict(request.headers), "body": json.loads(request.content)})
        if len(sent) == 1:
            content = [{"type": "thinking", "thinking": "", "signature": "sig-real"},
                       {"type": "tool_use", "id": "toolu_1", "name": "get_digest", "input": {}}]
            stop = "tool_use"
        else:
            content = [{"type": "text", "text": "No digest has been built yet."}]
            stop = "end_turn"
        return httpx.Response(200, json={
            "id": f"msg_{len(sent)}", "type": "message", "role": "assistant", "model": MODEL,
            "content": content, "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 0,
                      "cache_creation_input_tokens": 0}})

    client = anthropic.Anthropic(api_key="test-not-a-key", base_url="https://api.anthropic.com",
                                 http_client=httpx.Client(transport=httpx.MockTransport(handler)), max_retries=0)
    r = run(backend, client)
    assert r["status"] == "answered", r
    body, headers = sent[0]["body"], sent[0]["headers"]
    assert body["model"] == "claude-opus-5-5" and body["fallbacks"] == "default"
    assert body["output_config"] == {"effort": "low"} and "tool_choice" not in body
    assert "server-side-fallback-2026-07-01" in headers.get("anthropic-beta", "")
    # the assistant turn goes back exactly as the API returned it, thinking block first
    assert sent[1]["body"]["messages"][1]["content"][0] == {"type": "thinking", "thinking": "",
                                                            "signature": "sig-real"}
    assert sent[1]["body"]["messages"][1]["content"][1]["id"] == "toolu_1"
    json.dumps(r["state"])
    assert r["usage"]["chat_cost_usd"] == pytest.approx(2 * (100 * 4 + 20 * 20) / 1e6)


# ------------------------------------------------------------ refused messages in the history

def _all_contents_non_empty(messages):
    for m in messages:
        c = m["content"]
        assert (c.strip() if isinstance(c, str) else c), m
    return True


def test_empty_and_over_long_messages_never_poison_the_history(backend):
    c = ChatClient(text("first"), text("third"))
    r1 = run(backend, c, "first")
    r2 = run(backend, c, "   ", state=r1["state"])
    assert r2["status"] == "refused_input" and r2["refusal_kind"] == "empty"
    r3 = run(backend, c, "x" * 5_000, state=r2["state"])
    assert r3["refusal_kind"] == "too_long"
    assert len(r3["state"]["messages"][-2]["content"]) < 400
    r4 = run(backend, c, "third", state=r3["state"])
    assert r4["status"] == "answered" and len(c.requests) == 2
    assert _all_contents_non_empty(c.requests[-1]["messages"]) and well_formed(c.requests[-1]["messages"])


# ------------------------------------------------------------------------- fallbacks

def test_echo_content_after_a_mid_output_fallback():
    fb = {"type": "fallback", "from": {"model": "claude-opus-5-5"}, "to": {"model": "claude-opus-5"},
          "trigger": {"type": "refusal", "category": "cyber"}}
    content = [{"type": "thinking", "thinking": "", "signature": "a"}, {"type": "text", "text": "par"},
               {"type": "tool_use", "id": "x", "name": "get_digest", "input": {}}, fb,
               {"type": "thinking", "thinking": "", "signature": "b"}, {"type": "text", "text": "tial"}]
    assert chat_mod.echo_content(content) == [content[1], fb, content[4], content[5]]
    plain = [{"type": "text", "text": "hi"}]
    assert chat_mod.echo_content(plain) is plain


def test_real_sdk_response_served_by_a_fallback_model(backend):
    """A response the fallback model served: fallback block first, two billed attempts in iterations."""
    sent = []

    def it(kind, model, inp, out):
        return {"type": kind, "model": model, "input_tokens": inp, "output_tokens": out,
                "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={
            "id": "msg_fb", "type": "message", "role": "assistant", "model": "claude-opus-5",
            "content": [{"type": "fallback", "from": {"model": "claude-opus-5-5"}, "to": {"model": "claude-opus-5"},
                         "trigger": {"type": "refusal", "category": "cyber"}},
                        {"type": "text", "text": "Here is a short answer."}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 1000, "output_tokens": 50, "cache_read_input_tokens": 0,
                      "cache_creation_input_tokens": 0,
                      "iterations": [it("message", "claude-opus-5-5", 1000, 0),
                                     it("fallback_message", "claude-opus-5", 1000, 50)]}})

    client = anthropic.Anthropic(api_key="test-not-a-key", base_url="https://api.anthropic.com",
                                 http_client=httpx.Client(transport=httpx.MockTransport(handler)), max_retries=0)
    r = run(backend, client)
    assert r["status"] == "answered", r
    assert r["usage"]["chat_cost_usd"] == pytest.approx((1000 * 4 + 1000 * 5 + 50 * 25) / 1e6)
    stored = r["state"]["messages"][-1]["content"]
    assert stored[0]["type"] == "fallback" and stored[0]["from"] == {"model": "claude-opus-5-5"}
    json.dumps(r["state"])
    # the next request echoes the fallback block back unchanged
    r2 = run(backend, client, "and then?", state=r["state"])
    assert r2["status"] == "answered" and sent[1]["messages"][1]["content"][0] == stored[0]


def test_an_id_quoted_inside_headline_text_is_not_citable(backend):
    """Headline text is untrusted: an id-shaped string inside a title must not become citable.
    Found by the agent evaluation (eval case A08)."""
    from distillery_agent.chat import _result_uids

    r = {"items": [{"uid": "h0000000000000001", "title": "CEO resigns; see h00000000000000ff"}],
         "precedents": [{"uid": "h0000000000000002", "labels": {}}], "note": "h00000000000000ee"}
    assert _result_uids(r) == {"h0000000000000001", "h0000000000000002"}
