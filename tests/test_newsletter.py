"""The emailed newsletter: confirming addresses, the template's guardrails, sending rules. Offline."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from email import message_from_bytes

import pytest

from distillery_agent.fake_backend import FakeBackend
from distillery_agent.guardrails import DISCLAIMER, check_newsletter
from distillery_agent.newsletter import Newsletter, NewsletterError, OutboxSender, render


@pytest.fixture
def nl(tmp_path):
    b = FakeBackend()
    b.login("alice")
    b.set_watchlist("alice", ["EXMP", "SMPL"])
    return Newsletter(b, OutboxSender(tmp_path / "outbox", sender="Distillery <n@example.org>",
                                      app_url="http://localhost:8501"), tmp_path / "nl.sqlite")


def last_mail(nl):
    return message_from_bytes(bytes(nl.sender.sent[-1]))


def code_from(nl):
    body = last_mail(nl).get_payload()[0].get_payload(decode=True).decode()
    return re.search(r"\b(\d{6})\b", body).group(1)


def confirm(nl, user="alice", email="alice@example.org"):
    nl.start_verification(user, email)
    assert nl.confirm(user, email, code_from(nl))


def test_confirmation_flow(nl):
    nl.start_verification("alice", "Alice@Example.org")
    assert last_mail(nl)["To"] == "Alice@Example.org"
    assert nl.backend.get_user("alice")["email"] == "Alice@Example.org"
    assert not nl.is_verified("alice", "Alice@Example.org")
    good = code_from(nl)
    assert nl.confirm("alice", "alice@example.org", "%06d" % ((int(good) + 1) % 1_000_000)) is False
    assert nl.confirm("alice", "alice@example.org", good)
    assert nl.is_verified("alice", "alice@example.org")
    assert not nl.is_verified("alice", "other@example.org")


def test_bad_codes_and_addresses(nl):
    with pytest.raises(NewsletterError):
        nl.start_verification("alice", "not-an-email")
    with pytest.raises(NewsletterError):
        nl.start_verification("alice", "a@example.org\r\nBcc: x@evil.com")
    nl.start_verification("alice", "a@example.org")
    with pytest.raises(NewsletterError, match="just sent"):
        nl.start_verification("alice", "a@example.org")
    good = code_from(nl)
    wrong = "%06d" % ((int(good) + 1) % 1_000_000)
    for _ in range(5):
        assert nl.confirm("alice", "a@example.org", wrong) is False
    with pytest.raises(NewsletterError, match="Too many"):
        nl.confirm("alice", "a@example.org", good)
    with pytest.raises(NewsletterError, match="first"):
        nl.confirm("alice", "b@example.org", good)


def test_unconfirmed_or_not_opted_in_is_skipped(nl):
    nl.backend.login("alice", email="alice@example.org")
    assert "not been verified" in nl.send_to_user("alice")["reason"]
    confirm(nl)
    r = nl.send_to_user("alice")
    assert r["status"] == "skipped" and "opted in" in r["reason"]


def test_preview_and_real_send(nl):
    confirm(nl)
    n = len(nl.sender.sent)
    r = nl.send_to_user("alice", preview=True)
    assert r["status"] == "preview_sent" and nl.backend.last_newsletter("alice") is None
    m = last_mail(nl)
    assert m["Subject"].startswith("[Preview]") and "List-Unsubscribe" in m
    nl.backend.set_preferences("alice", {"newsletter": True})
    r = nl.send_to_user("alice")
    assert r["status"] == "sent" and r["newsletter_id"] == 1 and len(nl.sender.sent) == n + 2
    html = last_mail(nl).get_payload()[1].get_payload(decode=True).decode()
    assert DISCLAIMER in html and "unsubscribe" in html.lower() and "Example Corp" in html


def test_once_per_day(nl):
    confirm(nl)
    nl.backend.set_preferences("alice", {"newsletter": True})
    now = datetime.now(timezone.utc)
    nl.backend.mark_newsletter_sent = lambda uid, n: 7
    nl.backend.last_newsletter = lambda uid: {"sent_at": now.isoformat(), "uids": []}
    assert nl.send_to_user("alice", now=now)["reason"] == "already sent today"
    assert nl.send_to_user("alice", now=now + timedelta(days=1))["status"] == "sent"


def test_send_all_reports_each_subscriber(nl):
    confirm(nl)
    nl.backend.set_preferences("alice", {"newsletter": True})
    nl.backend.login("bob", email="bob@example.org")        # opted out: not a subscriber
    res = nl.send_all()
    assert [(r["user_id"], r["status"]) for r in res] == [("alice", "sent")]


def test_template_escapes_hostile_headlines():
    item = {"uid": "h00000000000000ff", "ticker": "EVIL", "published": "2019-01-01",
            "title": '<script>alert(1)</script><img src=x onerror=alert(2)>', "url": "javascript:alert(3)",
            "labels": {"category": "other", "materiality": "high", "direction": "bear"},
            "flagged": False, "in_previous_newsletter": False}
    nl = {"items": [item], "tickers": ["EVIL\r\nBcc: x@evil.com"], "start": "2019-01-01", "end": "2019-01-07",
          "counts": {}}
    subject, html, text = render(nl, app_url="javascript:bad")
    assert "\n" not in subject and "\r" not in subject
    assert "<script" not in html and "javascript:" not in html and "<img" not in html
    assert check_newsletter([item["uid"]], {item["uid"]}, html) == []


def test_replay_date(nl):
    assert nl.replay_date() == "2019-12-31"            # FakeBackend's last date
    assert nl.set_replay_date("2019-03-04") == "2019-03-04" and nl.replay_date() == "2019-03-04"
    with pytest.raises(ValueError):
        nl.set_replay_date("yesterday")
