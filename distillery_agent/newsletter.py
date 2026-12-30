"""The emailed newsletter: confirm a user's address, build the email, send it over SMTP.

    from distillery_agent.newsletter import Newsletter
    nl = Newsletter.from_env(backend)                 # SMTP settings from .env (see below)
    nl.start_verification("local", "me@example.com")  # emails a 6-digit code
    nl.confirm("local", "me@example.com", "123456")   # -> True once the code matches
    nl.send_to_user("local", as_of="2019-12-31")      # one user's newsletter
    nl.send_all(as_of="2019-12-31")                   # every opted-in subscriber (the scheduled job)

The backend supplies the data (build_newsletter, newsletter_subscribers, mark_newsletter_sent); this
module adds what docs/backend_interface.md leaves to the newsletter side: the template, confirming
addresses, sending, and the "current replay date" (the corpus ends in 2020, so "today" is replayed).

Settings, in .env or the environment (never in code):
    SMTP_HOST=smtp.gmail.com        SMTP_PORT=587          SMTP_SECURITY=starttls   (starttls | ssl | none)
    SMTP_USERNAME=you@gmail.com     SMTP_PASSWORD=<app password>
    SMTP_FROM="Distillery <you@gmail.com>"                 APP_URL=http://localhost:8501
Without SMTP_HOST, emails are written as .eml files to data/outbox/ instead of being sent, so the whole
flow can be tried without an account.

Guardrails (distillery_agent/guardrails.py), all checked before anything is sent:
  * only to the user's own address on file, and only once that address is confirmed with a code
  * only to users who opted in, at most once per UTC day (previews excepted, which are never logged)
  * headline text and links escaped; no script; an unsubscribe line and the not-advice notice present
  * at most 25 items, every one from the newsletter the backend built; subject has no line breaks
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
import secrets
import smtplib
import sqlite3
import ssl
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from email.message import EmailMessage
from email.utils import formatdate, make_msgid, parseaddr
from pathlib import Path

from . import paths
from .guardrails import (DISCLAIMER, MAX_NEWSLETTER_ITEMS, can_send_today, check_newsletter, check_recipient,
                         escape_text, safe_link, safe_subject)

log = logging.getLogger("distillery_agent")

NEWSLETTER_DB = paths._path("DISTILLERY_NEWSLETTER_DB", paths.DATA / "newsletter.sqlite")
OUTBOX = paths._path("DISTILLERY_OUTBOX", paths.DATA / "outbox")
CODE_TTL_MIN = 15
MAX_CODE_ATTEMPTS = 5
RESEND_AFTER_S = 60

_SCHEMA = """
CREATE TABLE IF NOT EXISTS email_verification (
    user_id     TEXT PRIMARY KEY,
    email       TEXT NOT NULL,
    code_hash   TEXT,
    salt        TEXT,
    sent_at     TEXT,
    expires_at  TEXT,
    attempts    INTEGER NOT NULL DEFAULT 0,
    verified_at TEXT
);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

MARK = {"high": "#b42318", "medium": "#b54708", "low": "#667085"}
ARROW = {"bull": "&#9650; bull", "bear": "&#9660; bear", "neutral": "&#9644; neutral"}


def _inert(text) -> str:
    """Headline text for the email: escaped, and with = and : encoded too, so text such as
    "onerror=" or "javascript:" inside a headline is shown as written but is never markup and never
    trips check_newsletter's markup scan (which would otherwise block the whole email)."""
    return escape_text(text).replace("=", "&#61;").replace(":", "&#58;")


class NewsletterError(Exception):
    """A failure whose message is safe to show the user."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(d: datetime) -> str:
    return d.isoformat(timespec="seconds")


def _norm_email(e: str) -> str:
    return (e or "").strip().lower()


# ------------------------------------------------------------------------------------- senders

@dataclass
class SmtpConfig:
    host: str
    port: int = 587
    security: str = "starttls"          # starttls | ssl | none
    username: str | None = None
    password: str | None = None
    sender: str = ""
    app_url: str = ""

    @classmethod
    def from_env(cls) -> "SmtpConfig | None":
        from .llm import load_dotenv

        load_dotenv()
        host = os.environ.get("SMTP_HOST", "").strip()
        if not host:
            return None
        security = os.environ.get("SMTP_SECURITY", "starttls").strip().lower()
        if security not in ("starttls", "ssl", "none"):
            raise NewsletterError("SMTP_SECURITY must be starttls, ssl or none")
        default_port = {"starttls": 587, "ssl": 465, "none": 25}[security]
        username = os.environ.get("SMTP_USERNAME") or None
        return cls(host=host, port=int(os.environ.get("SMTP_PORT") or default_port), security=security,
                   username=username, password=os.environ.get("SMTP_PASSWORD") or None,
                   sender=os.environ.get("SMTP_FROM") or username or "",
                   app_url=os.environ.get("APP_URL", "").strip())


class SmtpSender:
    """Sends through an SMTP server (Gmail, Outlook, a university server, SendGrid's SMTP relay, ...)."""

    kind = "smtp"

    def __init__(self, config: SmtpConfig, timeout_s: float = 20.0):
        if not config.sender or "@" not in parseaddr(config.sender)[1]:
            raise NewsletterError("SMTP_FROM (or SMTP_USERNAME) must be an email address")
        self.config, self.timeout_s = config, timeout_s

    def send(self, msg: EmailMessage) -> None:
        c = self.config
        try:
            ctx = ssl.create_default_context()
            if c.security == "ssl":
                server = smtplib.SMTP_SSL(c.host, c.port, timeout=self.timeout_s, context=ctx)
            else:
                server = smtplib.SMTP(c.host, c.port, timeout=self.timeout_s)
            with server:
                if c.security == "starttls":
                    server.starttls(context=ctx)
                if c.username:
                    server.login(c.username, c.password or "")
                server.send_message(msg)
        except smtplib.SMTPAuthenticationError as exc:
            raise NewsletterError("The mail server refused the login. Check SMTP_USERNAME and SMTP_PASSWORD "
                                  "(Gmail needs an app password).") from exc
        except (smtplib.SMTPException, OSError) as exc:
            log.warning("SMTP send failed: %s", exc)
            raise NewsletterError(f"Could not send the email ({type(exc).__name__}). "
                                  "Check the SMTP settings and try again.") from exc


class OutboxSender:
    """Writes each email as an .eml file instead of sending it: for trying the flow without SMTP, and
    for --dry-run. Open the files with any mail program."""

    kind = "outbox"

    def __init__(self, folder: Path = OUTBOX, sender: str = "Distillery <newsletter@localhost>", app_url: str = ""):
        self.folder = Path(folder)
        self.config = SmtpConfig(host="", sender=sender, app_url=app_url)
        self.sent: list[EmailMessage] = []

    def send(self, msg: EmailMessage) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        to = re.sub(r"[^A-Za-z0-9@._-]", "_", parseaddr(msg["To"])[1])
        name = f"{_now().strftime('%Y%m%dT%H%M%S')}_{to}_{secrets.token_hex(3)}.eml"
        (self.folder / name).write_bytes(bytes(msg))
        self.sent.append(msg)


# ------------------------------------------------------------------------------------- template

def render(newsletter: dict, app_url: str = "", preview: bool = False) -> tuple[str, str, str]:
    """(subject, html, text) for a newsletter dict from Backend.build_newsletter. Every piece of
    headline data is escaped; links are kept only when they are plain http(s)."""
    items = newsletter["items"][:MAX_NEWSLETTER_ITEMS]
    tickers = ", ".join(newsletter.get("tickers", []))
    high = sum(1 for i in items if i["labels"]["materiality"] == "high")
    subject = safe_subject(f"{'[Preview] ' if preview else ''}Distillery: {len(items)} headline(s) for "
                           f"{tickers}, {newsletter['start']} to {newsletter['end']}"
                           + (f" ({high} high)" if high else ""))
    app = safe_link(app_url)
    rows_html, rows_text = [], []
    for i in items:
        lab = i["labels"]
        title = _inert(i["title"])
        link = safe_link(i.get("url", ""))
        title_html = f'<a href="{link}" style="color:#101828">{title}</a>' if link else title
        flags = []
        if i.get("flagged"):
            flags.append("flagged: the model was unsure")
        if not i.get("in_previous_newsletter", False):
            flags.append("new")
        flag_html = (f'<div style="font-size:12px;color:#667085">{escape_text(", ".join(flags))}</div>'
                     if flags else "")
        rows_html.append(
            '<tr><td style="padding:10px 8px;border-bottom:1px solid #eaecf0;vertical-align:top;white-space:nowrap">'
            f'<b>{_inert(i["ticker"])}</b><br><span style="font-size:12px;color:#667085">'
            f'{escape_text(i["published"])}</span></td>'
            f'<td style="padding:10px 8px;border-bottom:1px solid #eaecf0">{title_html}'
            f'<div style="font-size:13px;margin-top:4px">'
            f'<span style="color:{MARK.get(lab["materiality"], "#667085")};font-weight:600">'
            f'{_inert(lab["materiality"])}</span> &middot; {_inert(lab["category"])} &middot; '
            f'{ARROW.get(lab["direction"], _inert(lab["direction"]))}</div>{flag_html}</td></tr>')
        rows_text.append(f"- [{i['ticker']}] {i['published']}  {i['title']}\n"
                         f"  {lab['materiality']} / {lab['category']} / {lab['direction']}"
                         + (f"  ({', '.join(flags)})" if flags else "") + (f"\n  {i['url']}" if link else ""))
    if not items:
        rows_html.append('<tr><td colspan="2" style="padding:16px 8px;color:#667085">'
                         "No headlines for your watchlist in this period.</td></tr>")
        rows_text.append("No headlines for your watchlist in this period.")

    hidden = newsletter.get("counts", {}).get("hidden_by_preferences", 0)
    more = len(newsletter["items"]) - len(items)
    notes = []
    if hidden:
        notes.append(f"{hidden} lower-priority headline(s) hidden by your preferences.")
    if more > 0:
        notes.append(f"{more} more headline(s) not shown; open the app for the full list.")
    manage = (f'<a href="{app}">open Distillery</a> and turn off the newsletter in Settings'
              if app else "turn off the newsletter in Settings in the Distillery app")
    html_body = f"""<!DOCTYPE html>
<html><body style="margin:0;padding:0;background:#f9fafb;font-family:Arial,Helvetica,sans-serif;color:#101828">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0"><tr><td align="center" style="padding:24px 12px">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="max-width:640px;background:#ffffff;border:1px solid #eaecf0;border-radius:8px">
<tr><td style="padding:20px 20px 4px 20px">
<div style="font-size:20px;font-weight:700">Distillery news digest</div>
<div style="font-size:14px;color:#475467;margin-top:4px">{_inert(tickers)} &middot; {escape_text(newsletter['start'])} to {escape_text(newsletter['end'])} (replayed news)</div>
</td></tr>
<tr><td style="padding:12px 12px">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="font-size:14px">{''.join(rows_html)}</table>
{''.join(f'<p style="font-size:13px;color:#475467;margin:10px 8px 0">{escape_text(n)}</p>' for n in notes)}
</td></tr>
<tr><td style="padding:12px 20px 20px 20px;font-size:12px;color:#667085;border-top:1px solid #eaecf0">
<p style="margin:0 0 6px">{escape_text(DISCLAIMER)}</p>
<p style="margin:0">You get this because you opted in to the Distillery newsletter. To unsubscribe, {manage}.</p>
</td></tr></table></td></tr></table></body></html>"""
    text_body = (f"Distillery news digest\n{tickers}, {newsletter['start']} to {newsletter['end']} (replayed news)\n\n"
                 + "\n".join(rows_text) + ("\n\n" + "\n".join(notes) if notes else "")
                 + f"\n\n{DISCLAIMER}\nTo unsubscribe, turn off the newsletter in Settings in the Distillery app"
                 + (f": {app_url}" if app else ".") + "\n")
    return subject, html_body, text_body


def _message(sender: str, to: str, subject: str, html_body: str, text_body: str, app_url: str = "") -> EmailMessage:
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = to
    msg["Subject"] = safe_subject(subject)
    msg["Date"] = formatdate(localtime=False)
    msg["Message-ID"] = make_msgid(domain=(parseaddr(sender)[1].split("@")[-1] or "localhost"))
    unsub = [f"<mailto:{parseaddr(sender)[1]}?subject=unsubscribe>"]
    if safe_link(app_url):
        unsub.insert(0, f"<{app_url}>")
    msg["List-Unsubscribe"] = ", ".join(unsub)
    msg.set_content(text_body)
    msg.add_alternative(html_body, subtype="html")
    return msg


# ------------------------------------------------------------------------------------- the service

class Newsletter:
    def __init__(self, backend, sender, db_path: Path = NEWSLETTER_DB):
        self.backend, self.sender = backend, sender
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._conn()) as con, con:
            con.executescript(_SCHEMA)

    @classmethod
    def from_env(cls, backend, db_path: Path = NEWSLETTER_DB, dry_run: bool = False) -> "Newsletter":
        """SMTP when SMTP_HOST is set (and not dry_run); otherwise .eml files in data/outbox/."""
        cfg = SmtpConfig.from_env()
        if cfg and not dry_run:
            return cls(backend, SmtpSender(cfg), db_path)
        app_url = cfg.app_url if cfg else os.environ.get("APP_URL", "")
        sender = (cfg.sender if cfg and cfg.sender else "Distillery <newsletter@localhost>")
        return cls(backend, OutboxSender(OUTBOX, sender=sender, app_url=app_url), db_path)

    def _conn(self):
        return sqlite3.connect(self.db_path, timeout=10)

    @property
    def mode(self) -> str:
        return self.sender.kind

    # ---- confirming the address --------------------------------------------------------------
    def start_verification(self, user_id: str, email: str) -> dict:
        """Save the address on the user and email them a 6-digit code. The address only receives
        newsletters once confirm() has matched the code."""
        email = (email or "").strip()
        if check_recipient(email, {"email": email, "email_verified": True}):
            raise NewsletterError("That doesn't look like a valid email address.")
        row = self._row(user_id)
        if row and row["email"] == _norm_email(email) and row["sent_at"]:
            wait = RESEND_AFTER_S - (_now() - datetime.fromisoformat(row["sent_at"])).total_seconds()
            if wait > 0 and not row["verified_at"]:
                raise NewsletterError(f"A code was just sent; you can ask for another in {int(wait) + 1} s.")
        self.backend.login(user_id, email=email)
        code = f"{secrets.randbelow(1_000_000):06d}"
        salt = secrets.token_hex(8)
        sent_at = _now()
        subject = "Your Distillery confirmation code"
        text = (f"Your code is {code}. It expires in {CODE_TTL_MIN} minutes.\n\n"
                "Enter it in the Distillery app to receive the newsletter at this address. If you did not "
                "ask for this, ignore this email.\n")
        html_body = (f"<p>Your code is <b style=\"font-size:20px;letter-spacing:2px\">{code}</b>. "
                     f"It expires in {CODE_TTL_MIN} minutes.</p><p>Enter it in the Distillery app to receive the "
                     "newsletter at this address. If you did not ask for this, ignore this email.</p>")
        self.sender.send(_message(self.sender.config.sender, email, subject, html_body, text))
        with closing(self._conn()) as con, con:
            con.execute("INSERT INTO email_verification (user_id, email, code_hash, salt, sent_at, expires_at, "
                        "attempts, verified_at) VALUES (?,?,?,?,?,?,0,NULL) ON CONFLICT(user_id) DO UPDATE SET "
                        "email=excluded.email, code_hash=excluded.code_hash, salt=excluded.salt, "
                        "sent_at=excluded.sent_at, expires_at=excluded.expires_at, attempts=0, verified_at=NULL",
                        (user_id, _norm_email(email), _hash(code, salt), salt, _iso(sent_at),
                         _iso(sent_at + timedelta(minutes=CODE_TTL_MIN))))
        return {"email": email, "expires_in_min": CODE_TTL_MIN, "mode": self.mode}

    def confirm(self, user_id: str, email: str, code: str) -> bool:
        row = self._row(user_id)
        if not row or row["email"] != _norm_email(email) or not row["code_hash"]:
            raise NewsletterError("Ask for a code for this address first.")
        if row["verified_at"]:
            return True
        if row["attempts"] >= MAX_CODE_ATTEMPTS:
            raise NewsletterError("Too many wrong codes; ask for a new one.")
        if _now() > datetime.fromisoformat(row["expires_at"]):
            raise NewsletterError("That code has expired; ask for a new one.")
        ok = hmac.compare_digest(_hash(re.sub(r"\s", "", code or ""), row["salt"]), row["code_hash"])
        with closing(self._conn()) as con, con:
            if ok:
                con.execute("UPDATE email_verification SET verified_at=?, code_hash=NULL WHERE user_id=?",
                            (_iso(_now()), user_id))
            else:
                con.execute("UPDATE email_verification SET attempts=attempts+1 WHERE user_id=?", (user_id,))
        return ok

    def is_verified(self, user_id: str, email: str | None) -> bool:
        row = self._row(user_id)
        return bool(row and email and row["verified_at"] and row["email"] == _norm_email(email))

    def _row(self, user_id: str) -> dict | None:
        with closing(self._conn()) as con:
            r = con.execute("SELECT email, code_hash, salt, sent_at, expires_at, attempts, verified_at "
                            "FROM email_verification WHERE user_id=?", (user_id,)).fetchone()
        if r is None:
            return None
        return dict(zip(("email", "code_hash", "salt", "sent_at", "expires_at", "attempts", "verified_at"), r))

    # ---- the replayed "today" --------------------------------------------------------------------
    def replay_date(self) -> str:
        with closing(self._conn()) as con:
            r = con.execute("SELECT value FROM settings WHERE key='replay_date'").fetchone()
        return r[0] if r else self.backend.status()["last_date"]

    def set_replay_date(self, value: str) -> str:
        d = date.fromisoformat(value).isoformat()
        with closing(self._conn()) as con, con:
            con.execute("INSERT INTO settings (key, value) VALUES ('replay_date', ?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (d,))
        return d

    # ---- sending -----------------------------------------------------------------------------------
    def build(self, user_id: str, as_of: str | None = None, preview: bool = False) -> dict:
        """The newsletter and the email for it, with every check run; nothing is sent."""
        nl = self.backend.build_newsletter(user_id, as_of=as_of or self.replay_date())
        subject, html_body, text_body = render(nl, self.sender.config.app_url, preview=preview)
        uids = [i["uid"] for i in nl["items"][:MAX_NEWSLETTER_ITEMS]]
        issues = check_newsletter(uids, {i["uid"] for i in nl["items"]}, html_body)
        return {"newsletter": nl, "subject": subject, "html": html_body, "text": text_body, "issues": issues}

    def send_to_user(self, user_id: str, as_of: str | None = None, preview: bool = False,
                     now: datetime | None = None) -> dict:
        """Send one user's newsletter. Returns {status, reason, ...}; status is sent, preview_sent or
        skipped. A preview goes to the confirmed address only, ignores opt-in and the daily limit, and
        is not logged as sent (so it never hides headlines from the real newsletter)."""
        user = self.backend.get_user(user_id)
        if user is None:
            return {"status": "skipped", "reason": "unknown user"}
        email = user.get("email")
        issues = check_recipient(email or "", {"email": email, "email_verified": self.is_verified(user_id, email)})
        if issues:
            return {"status": "skipped", "reason": "; ".join(issues)}
        if not preview:
            last = self.backend.last_newsletter(user_id)
            ok, why = can_send_today(self.backend.get_preferences(user_id)["newsletter"],
                                     (last or {}).get("sent_at"), now)
            if not ok:
                return {"status": "skipped", "reason": why}
        try:
            built = self.build(user_id, as_of, preview=preview)
        except Exception as exc:  # BackendError: empty watchlist, date outside the corpus, ...
            return {"status": "skipped", "reason": str(exc)}
        if built["issues"]:
            return {"status": "skipped", "reason": "; ".join(built["issues"])}
        nl = built["newsletter"]
        if not nl["items"] and not preview:
            return {"status": "skipped", "reason": "no headlines for the watchlist in this period"}
        self.sender.send(_message(self.sender.config.sender, email, built["subject"], built["html"], built["text"],
                                  self.sender.config.app_url))
        out = {"status": "preview_sent" if preview else "sent", "reason": "ok", "email": email,
               "items": len(nl["items"][:MAX_NEWSLETTER_ITEMS]), "as_of": nl["as_of"], "mode": self.mode}
        if not preview:
            sent = dict(nl, items=nl["items"][:MAX_NEWSLETTER_ITEMS])
            out["newsletter_id"] = self.backend.mark_newsletter_sent(user_id, sent)
        return out

    def send_all(self, as_of: str | None = None, now: datetime | None = None) -> list[dict]:
        """The scheduled job: every opted-in subscriber. One failure never stops the others."""
        results = []
        for sub in self.backend.newsletter_subscribers():
            try:
                r = self.send_to_user(sub["user_id"], as_of=as_of, now=now)
            except NewsletterError as exc:
                r = {"status": "failed", "reason": str(exc)}
            except Exception as exc:
                log.exception("newsletter for %s failed", sub["user_id"])
                r = {"status": "failed", "reason": f"{type(exc).__name__}"}
            results.append({"user_id": sub["user_id"], **r})
        return results


def _hash(code: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{code}".encode()).hexdigest()


__all__ = ["Newsletter", "NewsletterError", "SmtpConfig", "SmtpSender", "OutboxSender", "render"]
