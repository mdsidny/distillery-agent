"""Send the newsletter to every opted-in, confirmed subscriber. Run it once a day from a scheduler.

    python scripts/send_newsletters.py                      # replay date from data/newsletter.sqlite
    python scripts/send_newsletters.py --as-of 2019-12-31   # a specific replayed "today"
    python scripts/send_newsletters.py --advance 7          # after sending, move the replay date on 7 days
    python scripts/send_newsletters.py --dry-run            # write .eml files to data/outbox/, send nothing
    python scripts/send_newsletters.py --fake               # FakeBackend: no model or data needed

SMTP settings come from .env (see distillery_agent/newsletter.py). Without SMTP_HOST every email goes to
data/outbox/ as if --dry-run were given. Never calls the LLM, so it costs nothing in any mode.

Scheduling: Windows Task Scheduler (action: .venv\\Scripts\\python.exe, argument: this script, start in:
the project folder), or cron on macOS/Linux:  15 7 * * *  cd /path/to/project && .venv/bin/python scripts/send_newsletters.py
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from distillery_agent.newsletter import Newsletter, NewsletterError  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--as-of", help="replayed date YYYY-MM-DD (default: the stored replay date)")
    ap.add_argument("--advance", type=int, default=0, help="days to move the stored replay date on after sending")
    ap.add_argument("--dry-run", action="store_true", help="write .eml files to data/outbox/ instead of sending")
    ap.add_argument("--fake", action="store_true", help="use FakeBackend (canned data)")
    a = ap.parse_args(argv)

    if a.fake:
        from distillery_agent.fake_backend import FakeBackend as Backend
    else:
        from distillery_agent.backend import Backend
    try:
        backend = Backend()
        nl = Newsletter.from_env(backend, dry_run=a.dry_run)
    except Exception as exc:
        print(f"Could not start: {exc}")
        return 2

    as_of = nl.set_replay_date(a.as_of) if a.as_of else nl.replay_date()
    print(f"Replay date {as_of}; sending by {nl.mode}" + (" (data/outbox/)" if nl.mode == "outbox" else ""))
    results = nl.send_all(as_of=as_of)
    for r in results:
        print(f"  {r['user_id']:<30} {r['status']:<8} {r.get('items', '')!s:>3}  {r['reason']}")
    sent = sum(r["status"] == "sent" for r in results)
    print(f"{sent} sent, {len(results) - sent} not sent, of {len(results)} subscriber(s).")
    if a.advance:
        new = nl.set_replay_date((date.fromisoformat(as_of) + timedelta(days=a.advance)).isoformat())
        print(f"Replay date moved on to {new}.")
    return 1 if any(r["status"] == "failed" for r in results) else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except NewsletterError as exc:
        print(exc)
        raise SystemExit(2)
