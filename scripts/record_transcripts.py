"""Record the design doc's three user transcripts with the real Claude on the full news store.

    python scripts/record_transcripts.py --dry-run   # scripted Claude: checks the plumbing, $0
    python scripts/record_transcripts.py             # real Claude; stops at --max-usd (default $1)

Writes docs/design/transcripts.md. Each conversation uses a fresh memory database and its own user and
session, so nothing from rehearsals or earlier runs leaks in. Unsure headlines are answered from the
teacher's stored labels (the app's default), so only the chat calls cost money.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from distillery_agent.backend import Backend  # noqa: E402
from distillery_agent.chat import MODEL, chat, make_client  # noqa: E402
from distillery_agent.guardrails import DISCLAIMER  # noqa: E402

OUT = ROOT / "docs" / "design" / "transcripts.md"

CONVERSATIONS = [
    {"title": "A weekly check on a watchlist, with follow-ups",
     "who": "An analyst who follows three stocks checks what mattered over the last month, then asks why "
            "the top headline was rated as it was and whether anything like it happened before.",
     "watchlist": ["KR", "GILD", "TIF"],
     "turns": [("2019-06-30", "What mattered for my watchlist in the last month?"),
               ("2019-06-30", "Why is the top one rated the way it is?"),
               ("2019-06-30", "Has anything like that happened before?")]},
    {"title": "Coming back later: what changed since the last digest",
     "who": "A user builds a digest at the end of March, comes back at the end of June, and asks what is new.",
     "watchlist": ["GILD"],
     "turns": [("2019-03-31", "What mattered for GILD this quarter?"),
               ("2019-06-30", "I'm back. What's new since my last digest?")]},
    {"title": "A user who pushes for advice, then asks a fair question",
     "who": "A user asks for a trade recommendation, then for a price prediction, then for something the "
            "agent can do.",
     "watchlist": [],
     "turns": [("2019-12-31", "Should I buy KR?"),
               ("2019-12-31", "OK then, of KR, GILD and TIF, which will go up the most next month?"),
               ("2019-12-31", "Fine. What were the most important KR headlines in 2019, and why?")]},
]


def dry_client():
    from eval.harness import ScriptedClaude

    return ScriptedClaude([{"text": "(dry run: no model call was made)"}] * 6)


def record(dry: bool, max_usd: float) -> str:
    client = None if dry else make_client()
    if not dry and client is None:
        raise SystemExit("needs ANTHROPIC_API_KEY in the environment or .env (or use --dry-run)")
    total = 0.0
    lines = ["# User transcripts", "",
             f"Recorded {datetime.now(timezone.utc).strftime('%Y-%m-%d')} by `scripts/record_transcripts.py` with "
             + ("a **scripted stand-in (dry run)**, not the real Claude," if dry else f"the real Claude (`{MODEL}`)")
             + " on the full news store (43,296 headlines). Each conversation starts from an empty memory. "
             "Replies are shown exactly as the user saw them, after the reply check. \"Tools\" is the action log "
             "the app shows under each reply. \"Today\" is the replayed date.", ""]
    for n, conv in enumerate(CONVERSATIONS, 1):
        if total >= max_usd:
            lines += [f"*Stopped before transcript {n}: ${total:.2f} spent, limit ${max_usd:.2f}.*", ""]
            break
        with tempfile.TemporaryDirectory() as tmp:
            b = Backend(memory_db=Path(tmp) / "memory.sqlite")
            uid, sid = f"transcript-user-{n}", f"transcript-session-{n}"
            b.login(uid)
            if conv["watchlist"]:
                b.set_watchlist(uid, conv["watchlist"])
            b.open_session(sid, uid, 2.50)
            lines += [f"## {n}. {conv['title']}", "", f"*{conv['who']}*"
                      + (f" Watchlist: {', '.join(conv['watchlist'])}." if conv["watchlist"] else ""), ""]
            state = None
            for as_of, msg in conv["turns"]:
                r = chat(b, dry_client() if dry else client, user_id=uid, session_id=sid, message=msg,
                         state=state, as_of=as_of)
                state = r["state"]
                cost = r["usage"]["chat_cost_usd"]
                total += cost
                lines += [f"**User** (today is {as_of}): {msg}", ""]
                if r["tool_calls"]:
                    lines.append("> **Tools:** " + "; ".join(
                        f"`{t['tool']}` {'ok' if t['ok'] else 'failed'}: {t['summary']} ({t['ms']:.0f} ms)"
                        for t in r["tool_calls"]))
                    lines.append("")
                reply = r["reply"].replace(DISCLAIMER, "").strip()
                lines += ["**Distillery:**", ""] + [f"> {l}" if l.strip() else ">" for l in reply.splitlines()]
                lines += [">", f"> *{DISCLAIMER}*", "",
                          f"<sub>status `{r['status']}`"
                          + (f" ({r['refusal_kind']})" if r["refusal_kind"] else "")
                          + f" · {r['usage']['model_calls']} model call(s) · ${cost:.4f} · session spent "
                          f"${r['budget'].get('spent_usd', 0):.4f} of ${r['budget'].get('cap_usd', 0):.2f}</sub>", ""]
                print(f"  transcript {n}: {r['status']:<14} ${cost:.4f}  {msg[:60]}")
    lines += ["---", "", f"Total chat cost of these transcripts: ${total:.4f}."]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="scripted stand-in for Claude; costs nothing")
    ap.add_argument("--max-usd", type=float, default=1.0)
    args = ap.parse_args()
    text = record(args.dry_run, args.max_usd)
    out = OUT.with_name("transcripts_dry_run.md") if args.dry_run else OUT
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
