"""Firebase login: the REST calls, the error messages and, above all, ID-token verification. Offline.

Tokens here are real RS256 JWTs signed with a key made for the test, served as Google's "public certs"
would be, so the signature check really runs. Firebase's HTTP endpoint is a fake that records requests.
"""

from __future__ import annotations

import datetime as dt
import time

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from google.auth import crypt, jwt

from distillery_agent.auth import AuthError, FirebaseAuth, FirebaseConfig
from distillery_agent.fake_backend import FakeBackend

PROJECT = "distillery-test"
UID = "Xq3bTz9KcLm0aPq1RsT2uVw3xYz4"   # the shape of a real Firebase uid: 28 letters and digits


def make_key(kid: str):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption()).decode()
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "securetoken.system.gserviceaccount.com")])
    now = dt.datetime.now(dt.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - dt.timedelta(days=1))
            .not_valid_after(now + dt.timedelta(days=1)).sign(key, hashes.SHA256()))
    return crypt.RSASigner.from_string(pem, key_id=kid), cert.public_bytes(serialization.Encoding.PEM).decode()


SIGNER, CERT = make_key("kid-1")
OTHER_SIGNER, _ = make_key("kid-1")          # same kid, different key: a forgery


def token(signer=SIGNER, **overrides) -> str:
    now = int(time.time())
    claims = {"iss": f"https://securetoken.google.com/{PROJECT}", "aud": PROJECT, "sub": UID,
              "auth_time": now - 5, "iat": now - 5, "exp": now + 3600, "email": "Alice@Example.org",
              "email_verified": True, "firebase": {"sign_in_provider": "password"}}
    claims.update(overrides)
    for k in [k for k, v in claims.items() if v is None]:
        del claims[k]
    return jwt.encode(signer, claims).decode()


class FakeFirebase:
    """Stands in for identitytoolkit.googleapis.com: returns queued (status, body) pairs."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def __call__(self, url, body):
        self.requests.append((url, body))
        return self.replies.pop(0) if self.replies else (200, {"idToken": token(), "localId": UID})


def error(code: str):
    return 400, {"error": {"code": 400, "message": code, "errors": [{"message": code}]}}


def make_auth(fb=None, certs=None) -> FirebaseAuth:
    return FirebaseAuth(FirebaseConfig(api_key="web-key", project_id=PROJECT), post=fb or FakeFirebase(),
                        certs=lambda: certs if certs is not None else {"kid-1": CERT})


# ---- configuration

def test_config_from_env(monkeypatch):
    for var in ("FIREBASE_API_KEY", "FIREBASE_PROJECT_ID"):
        monkeypatch.delenv(var, raising=False)
    assert FirebaseConfig.from_env() is None and FirebaseAuth.from_env() is None
    monkeypatch.setenv("FIREBASE_API_KEY", "k")
    with pytest.raises(AuthError, match="both"):
        FirebaseConfig.from_env()
    monkeypatch.setenv("FIREBASE_PROJECT_ID", " p ")
    assert FirebaseConfig.from_env() == FirebaseConfig(api_key="k", project_id="p")


# ---- the happy paths

def test_sign_in_uses_the_verified_token():
    fb = FakeFirebase()
    user = make_auth(fb).sign_in(" alice@example.org ", "hunter22")
    assert (user.uid, user.email, user.email_verified) == (UID, "alice@example.org", True)
    url, body = fb.requests[0]
    assert url == "https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key=web-key"
    assert body == {"email": "alice@example.org", "password": "hunter22", "returnSecureToken": True}


def test_sign_up_and_then_the_backend_accepts_the_uid():
    fb = FakeFirebase()
    user = make_auth(fb).sign_up("alice@example.org", "hunter22")
    assert "accounts:signUp" in fb.requests[0][0]
    b = FakeBackend()
    assert b.login(user.uid, email=user.email)["user_id"] == UID


def test_password_reset_does_not_reveal_whether_the_account_exists():
    fb = FakeFirebase((200, {"email": "a@b.org"}), error("EMAIL_NOT_FOUND"), error("TOO_MANY_ATTEMPTS_TRY_LATER"))
    auth = make_auth(fb)
    auth.send_password_reset("a@b.org")
    auth.send_password_reset("nobody@b.org")          # no error, same as an existing address
    assert fb.requests[0][1] == {"requestType": "PASSWORD_RESET", "email": "a@b.org"}
    with pytest.raises(AuthError, match="Too many attempts"):
        auth.send_password_reset("a@b.org")


# ---- errors Firebase returns

@pytest.mark.parametrize("code,expected", [
    ("INVALID_LOGIN_CREDENTIALS", "Wrong email or password"),
    ("EMAIL_NOT_FOUND", "Wrong email or password"),
    ("INVALID_PASSWORD", "Wrong email or password"),
    ("USER_DISABLED", "disabled"),
    ("OPERATION_NOT_ALLOWED", "not turned on"),
    ("TOO_MANY_ATTEMPTS_TRY_LATER : Access to this account has been temporarily disabled", "Too many attempts"),
    ("API key not valid. Please pass a valid API key.", "FIREBASE_API_KEY"),
    ("SOMETHING_NEW", "SOMETHING_NEW"),
])
def test_firebase_errors_become_safe_messages(code, expected):
    with pytest.raises(AuthError, match=expected):
        make_auth(FakeFirebase(error(code))).sign_in("a@b.org", "pw1234")


def test_sign_up_errors():
    with pytest.raises(AuthError, match="already exists"):
        make_auth(FakeFirebase(error("EMAIL_EXISTS"))).sign_up("a@b.org", "pw1234")
    with pytest.raises(AuthError, match="at least 6"):
        make_auth(FakeFirebase(error("WEAK_PASSWORD : Password should be at least 6 characters"))).sign_up(
            "a@b.org", "pw1234")


def test_bad_input_is_refused_before_calling_firebase():
    fb = FakeFirebase()
    auth = make_auth(fb)
    for email, pw, action in [("not-an-email", "pw1234", auth.sign_in), ("a@b.org", "", auth.sign_in),
                              ("a@b.org", "12345", auth.sign_up), ("", "pw1234", auth.sign_up)]:
        with pytest.raises(AuthError):
            action(email, pw)
    assert fb.requests == []


def test_network_failure_is_an_auth_error():
    def offline(url, body):
        raise AuthError("Could not reach Firebase. Check your internet connection and try again.")
    with pytest.raises(AuthError, match="Could not reach Firebase"):
        make_auth(offline).sign_in("a@b.org", "pw1234")


# ---- token verification: a sign-in only counts if the token is genuine

now = int(time.time())


@pytest.mark.parametrize("bad_token,why", [
    (lambda: token(signer=OTHER_SIGNER), "did not pass verification"),          # forged signature
    (lambda: token(aud="someone-elses-project"), "did not pass verification"),  # wrong audience
    (lambda: token(iss="https://securetoken.google.com/someone-else"), "not issued by Firebase"),
    (lambda: token(iss="https://accounts.google.com"), "not issued by Firebase"),
    (lambda: token(exp=now - 3600, iat=now - 7200, auth_time=now - 7200), "did not pass verification"),
    (lambda: token(auth_time=now + 3600), "future"),
    (lambda: token(auth_time=None), "auth_time"),
    (lambda: token(sub=""), "no valid user id"),
    (lambda: token(sub=None), "no valid user id"),
    (lambda: "not.a.token", "could not be read"),
    (lambda: "", "no usable token"),
])
def test_bad_tokens_are_refused(bad_token, why):
    fb = FakeFirebase((200, {"idToken": bad_token(), "localId": UID}))
    with pytest.raises(AuthError, match=why):
        make_auth(fb).sign_in("a@b.org", "pw1234")


def test_unknown_key_id_is_refused():
    fb = FakeFirebase((200, {"idToken": token(), "localId": UID}))
    with pytest.raises(AuthError, match="not signed by a current Google key"):
        make_auth(fb, certs={"some-other-kid": CERT}).sign_in("a@b.org", "pw1234")


def test_unsigned_token_is_refused():
    import base64
    import json

    def b64(d):
        return base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()
    unsigned = b64({"alg": "none", "kid": "kid-1"}) + "." + b64({"sub": UID, "aud": PROJECT}) + "."
    with pytest.raises(AuthError, match="not signed the way Firebase signs"):
        make_auth(FakeFirebase((200, {"idToken": unsigned, "localId": UID}))).sign_in("a@b.org", "pw1234")


def test_token_for_a_different_account_than_the_response_is_refused():
    fb = FakeFirebase((200, {"idToken": token(), "localId": "someoneElse123"}))
    with pytest.raises(AuthError, match="does not match"):
        make_auth(fb).sign_in("a@b.org", "pw1234")


def test_check_claims_directly():
    auth = make_auth()
    good = {"aud": PROJECT, "iss": f"https://securetoken.google.com/{PROJECT}", "sub": UID,
            "iat": now, "auth_time": now, "exp": now + 3600}
    assert auth.check_claims(good) == good
    with pytest.raises(AuthError, match="different Firebase project"):
        auth.check_claims({**good, "aud": "x"})
    with pytest.raises(AuthError, match="expired"):
        auth.check_claims({**good, "exp": now - 3600})
