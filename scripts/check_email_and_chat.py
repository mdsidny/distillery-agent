"""Check the two things that need your own accounts: sending email, and chatting with Claude.

    python scripts/check_email_and_chat.py --email you@example.com    # sends one demo newsletter email
    python scripts/check_email_and_chat.py --chat                     # one real chat turn (a few cents)
    python scripts/check_email_and_chat.py --email you@example.com --chat

Settings come from .env in the project folder (copy .env.example): SMTP_* for email, ANTHROPIC_API_KEY
for chat. Nothing secret is printed. The chat check uses the real news data if it is installed, else
the invented sample headlines, and stops at a $1.00 session cap (the spec's chat setting).
"""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from distillery_agent.newsletter import (NewsletterError, SmtpConfig, SmtpSender, _message,  # noqa: E402
                                         render)


def open_backend():
    from distillery_agent.backend import BackendError
    from distillery_agent.fake_backend import FakeBackend

    try:
        from distillery_agent.backend import Backend

        b = Backend()
        if b.status()["model_files_present"]:
            return b, "real news data", ["KR", "GILD", "TIF"], "2019-12-31"
    except (BackendError, ImportError):
        pass
    return FakeBackend(), "invented sample data", ["EXMP", "SMPL"], "2019-03-04"


def check_email(to: str) -> bool:
    print(f"\n== Email to {to}")
    try:
        cfg = SmtpConfig.from_env()
    except NewsletterError as exc:
        print(f"FAIL  {exc}")
        return False
    if cfg is None:
        print("FAIL  SMTP_HOST is not set in .env. Copy .env.example to .env and fill in the SMTP_* lines.")
        return False
    print(f"      server {cfg.host}:{cfg.port} ({cfg.security}), login {cfg.username or '(none)'}, "
          f"from {cfg.sender or '(not set)'}")
    backend, what, tickers, as_of = open_backend()
    user = f"check-{uuid.uuid4().hex[:8]}"
    try:
        backend.login(user, email=to)
        backend.set_watchlist(user, tickers)
        nl = backend.build_newsletter(user, as_of=as_of, days=31 if what.startswith("real") else 7)
        subject, html, text = render(nl, cfg.app_url, preview=True)
        SmtpSender(cfg).send(_message(cfg.sender, to, subject, html, text, cfg.app_url))
    except NewsletterError as exc:
        print(f"FAIL  {exc}")
        return False
    except Exception as exc:
        print(f"FAIL  {type(exc).__name__}: {exc}")
        return False
    finally:
        try:
            backend.delete_user(user)
        except Exception:
            pass
    print(f"PASS  sent \"{subject}\" ({len(nl['items'])} headline(s), {what}). Check the inbox and the spam folder.")
    return True


def check_chat() -> bool:
    print("\n== Chat with Claude")
    from distillery_agent.chat import chat, make_client

    client = make_client()
    if client is None:
        print("FAIL  ANTHROPIC_API_KEY is not set in .env.")
        return False
    backend, what, tickers, as_of = open_backend()
    user, session = "local", f"check-{uuid.uuid4().hex[:8]}"
    backend.login(user)
    backend.open_session(session, user, cap_usd=1.00)
    question = f"What mattered for {', '.join(tickers)} in the last year?"
    print(f"      {what}; asking: {question}")
    r = chat(backend, client, user_id=user, session_id=session, message=question, as_of=as_of)
    for t in r["tool_calls"]:
        print(f"      tool {t['tool']}: {'ok' if t['ok'] else 'failed'}, {t['summary']}")
    print(f"      {r['usage']['model_calls']} model call(s), ${r['usage']['chat_cost_usd']:.4f}")
    print("\n" + r["reply"] + "\n")
    if r["status"] != "answered":
        print(f"FAIL  status {r['status']}" + (f" ({'; '.join(r['issues'])})" if r["issues"] else ""))
        return False
    print("PASS  the chat answered and the reply passed the checks.")
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--email", metavar="ADDRESS", help="send a demo newsletter email to this address")
    ap.add_argument("--chat", action="store_true", help="make one real chat turn with Claude")
    a = ap.parse_args(argv)
    if not a.email and not a.chat:
        ap.error("give --email ADDRESS, --chat, or both")
    ok = True
    if a.email:
        ok &= check_email(a.email)
    if a.chat:
        ok &= check_chat()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
