"""Tool definitions for the chat orchestrator, and the one function that runs them.

    from distillery_agent.tools import TOOLS, run_tool
    client.messages.create(..., tools=TOOLS)
    for block in response.content:
        if block.type == "tool_use":
            result = run_tool(backend, block.name, block.input, user_id=uid, session_id=sid)
            # send back {"type": "tool_result", "tool_use_id": block.id,
            #            "content": json.dumps(result), "is_error": not result["ok"]}

Guardrails enforced here, whatever the model asks for:
  * allow-list: only the tools below run; any other name is refused
  * schema check: every argument is type-, range- and enum-checked here, unknown arguments are
    refused. (strict: true is deliberately not set: strict mode does not accept every keyword used
    below, such as minimum/maximum, and a rejected schema would fail every request.)
  * user_id and session_id come from the app, never from the model, so a prompt cannot read another
    user's memory or move spending to another ledger, and no tool can change the dollar cap
  * per-turn limit: the app passes a TurnCounter; past its limit every call is refused
  * results are data: headline text goes back inside JSON fields, never as instructions
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field

from . import taxonomy
from .backend import Backend, BackendError

DATE = {"type": "string", "description": "YYYY-MM-DD"}
TICKERS = {"type": "array", "items": {"type": "string"}, "description": "Ticker symbols, e.g. KR, GILD"}

TOOLS = [
    {
        "name": "build_digest",
        "description": ("Build the user's ranked digest of material news for tickers over a date range: fetches "
                        "the headlines, labels each with the trained student model, sends only low-confidence "
                        "ones to the LLM within the session budget, checks, ranks and saves it. Use this for "
                        "any 'what happened / what matters' request. Omit tickers to use the saved watchlist. "
                        "The corpus covers 2009-07-21 to 2020-06-11."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["start", "end"],
                         "properties": {
                             "tickers": TICKERS, "start": DATE, "end": DATE,
                             "min_materiality": {"type": "string", "enum": taxonomy.MATERIALITY},
                             "categories": {"type": "array", "items": {"type": "string", "enum": taxonomy.CATEGORIES}},
                             "directions": {"type": "array", "items": {"type": "string", "enum": taxonomy.DIRECTION}},
                         }},
    },
    {
        "name": "fetch_headlines",
        "description": "List headlines (no labels) for tickers between two dates, newest first.",
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["tickers", "start", "end"],
                         "properties": {"tickers": TICKERS, "start": DATE, "end": DATE,
                                        "limit": {"type": "integer", "minimum": 1, "maximum": 500}}},
    },
    {
        "name": "classify_headlines",
        "description": ("Label headlines by id with the student model: category, materiality, direction, "
                        "and a calibrated confidence for each."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["ids"],
                         "properties": {"ids": {"type": "array", "items": {"type": "string"}, "maxItems": 200}}},
    },
    {
        "name": "escalate_to_llm",
        "description": "Ask the teacher LLM to label one headline by id. Costs money unless already cached.",
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["id"],
                         "properties": {"id": {"type": "string"}}},
    },
    {
        "name": "find_similar",
        "description": ("Find past headlines similar to a text or to a stored headline id, with the labels "
                        "they were given. Pass before=YYYY-MM-DD to search only earlier news."),
        "input_schema": {"type": "object", "additionalProperties": False,
                         "properties": {"text": {"type": "string"}, "id": {"type": "string"},
                                        "k": {"type": "integer", "minimum": 1, "maximum": 20},
                                        "before": DATE}},
    },
    {
        "name": "explain_rating",
        "description": ("Explain why a headline got its labels: the model's confidence per field, whether the "
                        "LLM was used, and similar earlier headlines."),
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["id"],
                         "properties": {"id": {"type": "string"}}},
    },
    {
        "name": "changes_since_last",
        "description": "Compare the user's two most recent digests: new, dropped and relabelled headlines.",
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {}},
    },
    {
        "name": "get_digest",
        "description": "Return the user's latest saved digest (or one by id).",
        "input_schema": {"type": "object", "additionalProperties": False,
                         "properties": {"digest_id": {"type": "integer", "minimum": 1}}},
    },
]
_SCHEMAS = {t["name"]: t["input_schema"] for t in TOOLS}
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


class ToolArgError(Exception):
    pass


def _check(value, schema: dict, where: str) -> None:
    kind = schema.get("type")
    if kind == "object":
        if not isinstance(value, dict):
            raise ToolArgError(f"{where} must be an object")
        props = schema.get("properties", {})
        extra = set(value) - set(props)
        if extra and schema.get("additionalProperties") is False:
            raise ToolArgError(f"unknown argument(s): {', '.join(sorted(extra))}")
        for req in schema.get("required", []):
            if req not in value:
                raise ToolArgError(f"missing argument: {req}")
        for k, v in value.items():
            _check(v, props[k], k)
    elif kind == "array":
        if not isinstance(value, list):
            raise ToolArgError(f"{where} must be a list")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise ToolArgError(f"{where} has more than {schema['maxItems']} items")
        for i, v in enumerate(value):
            _check(v, schema["items"], f"{where}[{i}]")
    elif kind == "string":
        if not isinstance(value, str) or len(value) > 2_000:
            raise ToolArgError(f"{where} must be a string of at most 2,000 characters")
        if "enum" in schema and value not in schema["enum"]:
            raise ToolArgError(f"{where} must be one of {schema['enum']}")
        if schema.get("description") == "YYYY-MM-DD" and not _DATE_RE.fullmatch(value):
            raise ToolArgError(f"{where} must be a date as YYYY-MM-DD")
    elif kind == "integer":
        if not isinstance(value, int) or isinstance(value, bool):
            raise ToolArgError(f"{where} must be an integer")
        if value < schema.get("minimum", value) or value > schema.get("maximum", value):
            raise ToolArgError(f"{where} must be between {schema.get('minimum')} and {schema.get('maximum')}")


@dataclass
class TurnCounter:
    """Tool calls allowed in one user turn. Create a new one per user message."""
    limit: int = 8
    used: int = 0
    log: list[dict] = field(default_factory=list)


def run_tool(backend: Backend, name: str, args: dict, *, user_id: str, session_id: str,
             turn: TurnCounter | None = None) -> dict:
    """Run one tool call. Always returns {"ok": bool, "result" | "error": ...}; never raises for bad
    model output, so the orchestrator can hand the error back to the model as a tool_result."""
    t0 = time.perf_counter()
    try:
        if name not in _SCHEMAS:
            raise ToolArgError(f"unknown tool: {name}")
        if turn is not None:
            if turn.used >= turn.limit:
                raise ToolArgError(f"tool-call limit for this turn ({turn.limit}) reached")
            turn.used += 1
        _check(args, _SCHEMAS[name], "arguments")
        result = _dispatch(backend, name, args, user_id, session_id)
        out = {"ok": True, "result": result}
    except (ToolArgError, BackendError) as exc:
        out = {"ok": False, "error": str(exc)}
    except Exception as exc:  # last resort: a tool failure must never take the chat turn down
        logging.getLogger("distillery_agent").exception("tool %s failed", name)
        out = {"ok": False, "error": f"The {name} tool failed unexpectedly ({type(exc).__name__}); "
                                     "try again or ask differently."}
    if turn is not None:
        turn.log.append({"tool": name, "ok": out["ok"], "ms": round((time.perf_counter() - t0) * 1000, 1)})
    return out


def _dispatch(b: Backend, name: str, a: dict, user_id: str, session_id: str):
    if name == "build_digest":
        prefs = {k: a[k] for k in ("min_materiality", "categories", "directions") if k in a}
        return b.build_digest(user_id, session_id, a.get("tickers"), a["start"], a["end"], preferences=prefs)
    if name == "fetch_headlines":
        return b.fetch_headlines(a["tickers"], a["start"], a["end"], a.get("limit", 100))
    if name == "classify_headlines":
        return b.classify_headlines(a["ids"])
    if name == "escalate_to_llm":
        return b.escalate_to_llm(a["id"], session_id, user_id=user_id)
    if name == "find_similar":
        if ("text" in a) == ("id" in a):
            raise ToolArgError("give exactly one of text or id")
        return b.find_similar(text=a.get("text"), uid=a.get("id"), k=a.get("k", 5), before=a.get("before"))
    if name == "explain_rating":
        return b.explain(user_id, a["id"])
    if name == "changes_since_last":
        return b.changes_since_last(user_id)
    if name == "get_digest":
        return b.get_digest(user_id, a.get("digest_id"))
    raise ToolArgError(f"unknown tool: {name}")


def tool_result_block(tool_use_id: str, result: dict) -> dict:
    """The tool_result content block to send back to the model."""
    return {"type": "tool_result", "tool_use_id": tool_use_id, "content": json.dumps(result, default=str),
            "is_error": not result["ok"]}
