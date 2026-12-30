"""The Streamlit page's login flow, run headless with Streamlit's AppTest. Offline: FakeBackend, a fake
Firebase, the newsletter writing to a temp folder."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from distillery_agent import auth as auth_mod  # noqa: E402
from distillery_agent import newsletter as nl_mod  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")


class FakeAuth:
    def __init__(self):
        self.calls = []

    def sign_in(self, email, password):
        self.calls.append(("sign_in", email))
        if password != "right-password":
            raise auth_mod.AuthError("Wrong email or password.")
        return auth_mod.SignedIn(uid="uidAlice0000000000000000001", email=email.lower(), email_verified=True)

    def sign_up(self, email, password):
        self.calls.append(("sign_up", email))
        return auth_mod.SignedIn(uid="uidBob00000000000000000000002", email=email.lower(), email_verified=False)

    def send_password_reset(self, email):
        self.calls.append(("reset", email))


@pytest.fixture
def app(monkeypatch, tmp_path):
    import streamlit as st

    st.cache_resource.clear()
    monkeypatch.setenv("DISTILLERY_FAKE", "1")
    monkeypatch.setattr(nl_mod.Newsletter, "from_env", classmethod(
        lambda cls, backend, **kw: cls(backend, nl_mod.OutboxSender(tmp_path / "outbox", sender="D <d@example.org>",
                                                                   app_url=""), tmp_path / "nl.sqlite")))
    fake = FakeAuth()

    def configure(firebase: bool):
        monkeypatch.setattr(auth_mod.FirebaseAuth, "from_env", classmethod(lambda cls: fake if firebase else None))
        at = AppTest.from_file(APP, default_timeout=60)
        at.fake_auth = fake
        return at.run()
    yield configure
    st.cache_resource.clear()


def sidebar_text(at) -> str:
    return " ".join(str(m.value) for m in at.sidebar.markdown) + " " + \
           " ".join(str(m.value) for m in at.sidebar.caption)


def test_without_firebase_the_typed_user_id_still_works(app):
    at = app(firebase=False)
    assert not at.exception
    assert [t.label for t in at.sidebar.text_input] == ["User id"]
    assert at.session_state.user_id == "local"
    assert len(at.tabs) >= 5                        # the main app rendered


def test_with_firebase_the_app_waits_for_sign_in(app):
    at = app(firebase=True)
    assert not at.exception
    assert "user_id" not in at.session_state
    assert "Not signed in." in sidebar_text(at)
    assert [t.label for t in at.tabs] == ["Sign in", "Create account", "Forgot password"]
    assert not [t for t in at.sidebar.text_input if t.label == "User id"]   # no typed ids with Firebase


def test_wrong_password_shows_the_error_and_stays_signed_out(app):
    at = app(firebase=True)
    at.text_input(key="in_email").input("alice@example.org")
    at.text_input(key="in_password").input("wrong")
    at.button(key="in_go").click().run()
    assert not at.exception
    assert any("Wrong email or password" in e.value for e in at.error)
    assert "user_id" not in at.session_state


def test_sign_in_then_sign_out(app):
    at = app(firebase=True)
    at.text_input(key="in_email").input("Alice@Example.org")
    at.text_input(key="in_password").input("right-password")
    at.button(key="in_go").click().run()
    assert not at.exception
    assert at.session_state.user_id == "uidAlice0000000000000000001"
    assert at.session_state.session_id.startswith("web-") and at.session_state.session_id.endswith(
        "uidAlice0000000000000000001")
    assert "alice@example.org" in sidebar_text(at)
    assert len(at.tabs) >= 5                        # the main app rendered
    # the email reached the backend, so the newsletter tab offers it
    assert any(t.value == "alice@example.org" for t in at.text_input if t.label == "Email address")

    at.button(key="sign_out").click().run()
    assert not at.exception
    assert "user_id" not in at.session_state
    assert [t.label for t in at.tabs] == ["Sign in", "Create account", "Forgot password"]


def test_create_account_checks_the_two_passwords(app):
    at = app(firebase=True)
    at.text_input(key="up_email").input("bob@example.org")
    at.text_input(key="up_password").input("secret1")
    at.text_input(key="up_again").input("secret2")
    at.button(key="up_go").click().run()
    assert any("different" in e.value for e in at.error)
    assert ("sign_up", "bob@example.org") not in at.fake_auth.calls

    at.text_input(key="up_email").input("bob@example.org")
    at.text_input(key="up_password").input("secret1")
    at.text_input(key="up_again").input("secret1")
    at.button(key="up_go").click().run()
    assert not at.exception
    assert at.session_state.user_id == "uidBob00000000000000000000002"


def test_password_reset(app):
    at = app(firebase=True)
    at.text_input(key="reset_email").input("carol@example.org")
    at.button(key="reset_go").click().run()
    assert ("reset", "carol@example.org") in at.fake_auth.calls
    assert any("reset link" in s.value for s in at.success)


def test_half_configured_firebase_stops_with_a_clear_error(app, monkeypatch):
    def broken(cls):
        raise auth_mod.AuthError("Set both FIREBASE_API_KEY and FIREBASE_PROJECT_ID in .env, or neither.")
    monkeypatch.setattr(auth_mod.FirebaseAuth, "from_env", classmethod(broken))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("FIREBASE_API_KEY" in e.value for e in at.sidebar.error)
    assert "user_id" not in at.session_state
