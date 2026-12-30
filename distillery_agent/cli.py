"""Command-line front for the backend (milestone 1: fetch and classify in a command-line loop).

    python -m distillery_agent.cli status
    python -m distillery_agent.cli busiest --start 2019-01-01 --end 2019-12-31
    python -m distillery_agent.cli digest KR GILD --start 2019-01-01 --end 2019-12-31 [--min high] [--no-llm]
    python -m distillery_agent.cli similar "Acme withdraws full-year guidance" [--before 2019-01-01]
    python -m distillery_agent.cli explain <headline id>
    python -m distillery_agent.cli changes
    python -m distillery_agent.cli newsletter [--as-of 2019-12-31] [--days 7]   # cache only, $0
    python -m distillery_agent.cli loop          # interactive: type commands like the ones above

--live-demo turns on demo mode: unsure headlines really go to claude-opus-5 instead of reusing the
teacher's stored answers. THIS SPENDS MONEY on the API key's account (always under --budget).

--user picks whose memory to use (default "local"); --budget sets the session's dollar cap.
Not financial advice: the agent labels news, it does not recommend trades.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import uuid

from .backend import Backend, BackendError

DISCLAIMER = "Research tool. Not financial advice: labels describe news, they do not recommend trades."
MARK = {"high": "!!!", "medium": "!! ", "low": "!  "}


def print_digest(d: dict) -> None:
    c = d["counts"]
    print(f"\nDigest #{d['digest_id']}  {', '.join(d['tickers'])}  {d['start']} to {d['end']}")
    print(f"  {c['fetched']} fetched"
          + (f" (newest of {c['matching_in_range']})" if c.get("truncated") else "")
          + f", {c['unsure']} unsure, {c['escalated_ok']} answered by the LLM ({c['live_llm_calls']} live calls), "
          f"{c['flagged']} flagged, {c['shown']} shown, {c['hidden_by_preferences']} hidden by preferences")
    print(f"  LLM cost this digest: ${d['cost_usd']:.4f}   stopped: {d['stopped_reason']}\n")
    for i in d["items"]:
        lab = i["labels"]
        flag = " [flagged]" if i["flagged"] else ""
        print(f"{i['rank']:>3}. {MARK[lab['materiality']]} {i['published']} {i['ticker']:<6} {i['title']}")
        print(f"        {lab['category']} / {lab['materiality']} / {lab['direction']}  "
              f"conf {i['min_confidence']:.2f}  via {i['source']}{flag}  id {i['uid']}"
              + (f"  ({i['note']})" if i["note"] else ""))
    print("\nAction log:")
    for a in d["actions"]:
        print(f"  {a['tool']:<20} {a['ms']:>9.1f} ms  ${a['cost_usd']:.4f}  {a['detail']}")
    print(f"\n{DISCLAIMER}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="distillery", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", default="local")
    ap.add_argument("--session", default=None, help="session id (default: a new one per run)")
    ap.add_argument("--budget", type=float, default=0.50, help="LLM dollar cap for the session")
    ap.add_argument("--json", action="store_true", help="print raw JSON")
    ap.add_argument("--live-demo", action="store_true",
                    help="demo mode: really call claude-opus-5 for unsure headlines (costs money, capped by --budget)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    p = sub.add_parser("busiest")
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("-n", type=int, default=15)
    p = sub.add_parser("digest")
    p.add_argument("tickers", nargs="*", help="omit to use the saved watchlist")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--min", dest="min_materiality", choices=["low", "medium", "high"])
    p.add_argument("--no-llm", action="store_true", help="never make a live LLM call (cache still used)")
    p = sub.add_parser("similar")
    p.add_argument("text")
    p.add_argument("--before")
    p.add_argument("-k", type=int, default=5)
    p = sub.add_parser("explain")
    p.add_argument("uid")
    sub.add_parser("changes")
    p = sub.add_parser("watchlist")
    p.add_argument("tickers", nargs="*", help="give tickers to replace the watchlist")
    p = sub.add_parser("newsletter", help="the news for this user's newsletter (never calls the LLM)")
    p.add_argument("--as-of", dest="as_of")
    p.add_argument("--days", type=int)
    sub.add_parser("loop")
    p = sub.add_parser("chat", help="talk to the agent (calls claude-opus-5-5: costs money, capped by --budget)")
    p.add_argument("--as-of", dest="as_of", help="the replayed 'today' (default: the corpus's last date)")
    return ap


def chat_loop(args, backend: Backend, session: str) -> int:
    """A terminal conversation with the chat brain. Every message costs money on the API key."""
    from .chat import chat, make_client

    client = make_client()
    if client is None:
        print("error: no ANTHROPIC_API_KEY in the environment or .env", file=sys.stderr)
        return 1
    print(f"CHAT: every message calls claude-opus-5-5 and is charged to the API key's account "
          f"(capped at ${args.budget:.2f} for this session). Type quit to stop.", file=sys.stderr)
    state = None
    while True:
        try:
            line = input("you> ").strip()
        except EOFError:
            break
        if line in ("quit", "exit", "q"):
            break
        if not line:
            continue
        r = chat(backend, client, user_id=args.user, session_id=session, message=line, state=state,
                 as_of=args.as_of)
        state = r["state"]
        for t in r["tool_calls"]:
            print(f"  [{t['tool']}: {'ok' if t['ok'] else 'failed'}, {t['ms']:.0f} ms] {t['summary']}")
        print(f"agent> {r['reply']}")
        b = r["budget"]
        print(f"  [{r['status']}; this message ${r['usage']['chat_cost_usd']:.4f}; session spent "
              f"${b.get('spent_usd', 0):.4f} of ${b.get('cap_usd', 0):.2f}]")
    return 0


def run(args, backend: Backend, session: str) -> None:
    out = None
    if args.cmd == "status":
        out = {**backend.status(), "budget": backend.budget(session)}
    elif args.cmd == "busiest":
        out = backend.busiest_tickers(args.n, args.start, args.end)
    elif args.cmd == "digest":
        prefs = {"min_materiality": args.min_materiality} if args.min_materiality else None
        d = backend.build_digest(args.user, session, args.tickers or None, args.start, args.end, prefs,
                                 max_llm_calls=0 if args.no_llm else 25)
        if args.json:
            out = d
        else:
            print_digest(d)
            return
    elif args.cmd == "similar":
        out = backend.find_similar(text=args.text, k=args.k, before=args.before)
        if not args.json:
            for r in out:
                lab = r["labels"] or {}
                print(f"{r['similarity']:.3f}  {r['published']} {r['ticker']:<6} {r['title']}\n"
                      f"       {lab.get('category')} / {lab.get('materiality')} / {lab.get('direction')}")
            return
    elif args.cmd == "explain":
        out = backend.explain(args.user, args.uid)
    elif args.cmd == "changes":
        out = backend.changes_since_last(args.user)
    elif args.cmd == "newsletter":
        out = backend.build_newsletter(args.user, args.as_of, args.days)
        if not args.json:
            print(f"Newsletter for {args.user} ({out['email'] or 'no email on file'}), "
                  f"{out['start']} to {out['end']}: {len(out['items'])} item(s), opted in: {out['opted_in']}")
            for i in out["items"]:
                lab = i["labels"]
                print(f"  {i['published']} {i['ticker']:<6} {lab['materiality']:<6} {lab['direction']:<7} {i['title']}")
            print(DISCLAIMER)
            return
    elif args.cmd == "watchlist":
        out = backend.set_watchlist(args.user, args.tickers) if args.tickers else backend.get_watchlist(args.user)
    print(json.dumps(out, indent=2, default=str))


def main(argv: list[str] | None = None) -> int:
    # A Windows console may not be able to print every character in a headline (curly quotes,
    # accents). Replace what it cannot show instead of crashing.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        backend = Backend(reuse_teacher_labels=not args.live_demo)
        if not backend.escalator.reuse_teacher_labels:
            print(f"DEMO MODE: unsure headlines are sent to claude-opus-5 and charged to the API key's "
                  f"account (about $0.002-0.012 each, capped at ${args.budget:.2f} per session).", file=sys.stderr)
        backend.login(args.user)
        session = args.session or f"cli-{uuid.uuid4().hex[:12]}"
        backend.open_session(session, args.user, args.budget)
        if args.cmd == "chat":
            return chat_loop(args, backend, session)
        if args.cmd != "loop":
            run(args, backend, session)
            return 0
        print(f"Distillery agent, user '{args.user}', session budget ${args.budget:.2f}. "
              "Commands: status | busiest | digest | similar | explain | changes | watchlist | quit")
        print(DISCLAIMER)
        while True:
            try:
                line = input("distillery> ").strip()
            except EOFError:
                break
            if line in ("quit", "exit", "q"):
                break
            if not line:
                continue
            try:
                sub = ap.parse_args(["--user", args.user, "--budget", str(args.budget), *shlex.split(line)])
                if sub.cmd in ("loop", "chat"):
                    continue
                run(sub, backend, session)
            except SystemExit:
                pass  # argparse already printed the problem
            except BackendError as exc:
                print(f"error: {exc}")
        return 0
    except BackendError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
