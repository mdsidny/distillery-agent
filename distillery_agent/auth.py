"""Firebase login (email and password) for the front end.

    auth = FirebaseAuth.from_env()          # None when FIREBASE_API_KEY / FIREBASE_PROJECT_ID are unset
    user = auth.sign_in("a@b.com", "...")   # SignedIn(uid, email, email_verified), uid from a VERIFIED token
    backend.login(user.uid, email=user.email)

How it works: the password goes from the Streamlit server straight to Firebase's Auth REST API
(identitytoolkit.googleapis.com), which returns an ID token. Before trusting it we verify that token
ourselves, as Firebase's docs require: RS256 signature against Google's published keys, expiry, audience
(our project id), issuer, subject and auth_time. Only then is its `sub` claim used as the user id.

The backend never sees a password or a token: `backend.login()` gets the verified uid and email only.
Nothing here is stored: no password, no token, no refresh token. Signing in lasts for the browser tab's
Streamlit session; reloading the page signs you out.

Keys: FIREBASE_API_KEY is the project's *Web API key* (Firebase console > Project settings > General).
It identifies the project and is not a secret in the way a service-account key is, but it still lives
in .env, like every other setting. No service-account file is needed: verifying a token uses only
Google's public keys.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable

IDENTITY_URL = "https://identitytoolkit.googleapis.com/v1/accounts:{action}?key={key}"
CERTS_URL = "https://www.googleapis.com/robot/v1/metadata/x509/securetoken@system.gserviceaccount.com"
ISSUER = "https://securetoken.google.com/{project}"
TIMEOUT_S = 15.0
CLOCK_SKEW_S = 60          # tolerated difference between our clock and Google's
MIN_PASSWORD = 6           # Firebase's own minimum; it refuses shorter ones with WEAK_PASSWORD
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

# Firebase error codes -> a message that is safe to show. A wrong email and a wrong password get the
# same message, so the form does not reveal which addresses have accounts.
_WRONG = "Wrong email or password."
MESSAGES = {
    "INVALID_LOGIN_CREDENTIALS": _WRONG,
    "EMAIL_NOT_FOUND": _WRONG,
    "INVALID_PASSWORD": _WRONG,
    "INVALID_EMAIL": "That is not a valid email address.",
    "MISSING_PASSWORD": "Enter a password.",
    "EMAIL_EXISTS": "An account with that email already exists. Sign in instead.",
    "WEAK_PASSWORD": f"Choose a password of at least {MIN_PASSWORD} characters.",
    "USER_DISABLED": "This account has been disabled.",
    "TOO_MANY_ATTEMPTS_TRY_LATER": "Too many attempts. Wait a few minutes and try again.",
    "OPERATION_NOT_ALLOWED": "Email/password sign-in is not turned on in the Firebase project "
                             "(Firebase console > Authentication > Sign-in method).",
    "API_KEY_INVALID": "FIREBASE_API_KEY is not a valid key for this project.",
    "CONFIGURATION_NOT_FOUND": "Firebase Authentication is not set up for this project yet "
                               "(Firebase console > Authentication > Get started).",
}


class AuthError(Exception):
    """Any sign-in failure. The message is safe to show the user."""


@dataclass(frozen=True)
class SignedIn:
    uid: str
    email: str | None
    email_verified: bool


@dataclass(frozen=True)
class FirebaseConfig:
    api_key: str
    project_id: str

    @classmethod
    def from_env(cls) -> "FirebaseConfig | None":
        """Both variables set -> a config. Neither -> None (the app falls back to typed user ids).
        Only one of them -> an error, since that is a half-finished setup, not a choice."""
        from .llm import load_dotenv

        load_dotenv()
        key = os.environ.get("FIREBASE_API_KEY", "").strip()
        project = os.environ.get("FIREBASE_PROJECT_ID", "").strip()
        if not key and not project:
            return None
        if not key or not project:
            raise AuthError("Set both FIREBASE_API_KEY and FIREBASE_PROJECT_ID in .env, or neither.")
        return cls(api_key=key, project_id=project)


# ------------------------------------------------------------------------------- HTTP (injectable)

def http_post_json(url: str, body: dict) -> tuple[int, dict]:
    """POST JSON; return (status, parsed body). Network failures raise AuthError."""
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read() or b"{}")
        except ValueError:
            return exc.code, {}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise AuthError("Could not reach Firebase. Check your internet connection and try again.") from exc


class GoogleCerts:
    """Google's public signing keys for Firebase ID tokens, cached for as long as Google says."""

    def __init__(self, url: str = CERTS_URL):
        self.url, self._certs, self._expires, self._lock = url, {}, 0.0, threading.Lock()

    def __call__(self) -> dict[str, str]:
        with self._lock:
            if not self._certs or time.time() >= self._expires:
                try:
                    with urllib.request.urlopen(self.url, timeout=TIMEOUT_S) as resp:
                        certs = json.loads(resp.read())
                        m = re.search(r"max-age=(\d+)", resp.headers.get("Cache-Control", ""))
                except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                    raise AuthError("Could not fetch Google's signing keys to check the sign-in.") from exc
                self._certs, self._expires = certs, time.time() + (int(m.group(1)) if m else 3600)
            return self._certs


# ------------------------------------------------------------------------------- the service

class FirebaseAuth:
    def __init__(self, config: FirebaseConfig,
                 post: Callable[[str, dict], tuple[int, dict]] = http_post_json,
                 certs: Callable[[], dict[str, str]] | None = None,
                 now: Callable[[], float] = time.time):
        self.config, self._post, self._certs, self._now = config, post, certs or GoogleCerts(), now

    @classmethod
    def from_env(cls) -> "FirebaseAuth | None":
        cfg = FirebaseConfig.from_env()
        return cls(cfg) if cfg else None

    # ---- the three things the sign-in form does

    def sign_in(self, email: str, password: str) -> SignedIn:
        email = _check_email(email)
        if not password:
            raise AuthError(MESSAGES["MISSING_PASSWORD"])
        data = self._call("signInWithPassword", {"email": email, "password": password, "returnSecureToken": True})
        return self._signed_in(data)

    def sign_up(self, email: str, password: str) -> SignedIn:
        email = _check_email(email)
        if len(password or "") < MIN_PASSWORD:
            raise AuthError(MESSAGES["WEAK_PASSWORD"])
        data = self._call("signUp", {"email": email, "password": password, "returnSecureToken": True})
        return self._signed_in(data)

    def send_password_reset(self, email: str) -> None:
        """Ask Firebase to email a reset link. Says nothing about whether the account exists."""
        email = _check_email(email)
        try:
            self._call("sendOobCode", {"requestType": "PASSWORD_RESET", "email": email})
        except AuthError as exc:
            if str(exc) != _WRONG:      # EMAIL_NOT_FOUND: stay quiet, as for an address that exists
                raise

    # ---- token verification (Firebase docs: "Verify ID tokens using a third-party JWT library")

    def verify_id_token(self, id_token: str) -> dict:
        """Return the token's claims if it is a genuine, current Firebase ID token for this project."""
        from google.auth import jwt   # imported here so the app still starts without google-auth

        if not isinstance(id_token, str) or id_token.count(".") != 2:
            raise AuthError("Sign-in failed: Firebase returned no usable token.")
        try:
            header = jwt.decode_header(id_token)
        except ValueError as exc:
            raise AuthError("Sign-in failed: the token could not be read.") from exc
        if header.get("alg") != "RS256":
            raise AuthError("Sign-in failed: the token is not signed the way Firebase signs tokens.")
        certs = self._certs()
        if header.get("kid") not in certs:
            raise AuthError("Sign-in failed: the token was not signed by a current Google key.")
        project = self.config.project_id
        try:
            # checks the signature, exp and iat (with skew) and that aud is our project id
            claims = jwt.decode(id_token, certs={header["kid"]: certs[header["kid"]]}, audience=project,
                                clock_skew_in_seconds=CLOCK_SKEW_S)
        except ValueError as exc:
            raise AuthError("Sign-in failed: the token did not pass verification.") from exc
        return self.check_claims(claims)

    def check_claims(self, claims: dict) -> dict:
        """The claim checks Firebase lists, done explicitly (some overlap with jwt.decode's own)."""
        project, now = self.config.project_id, self._now()
        if claims.get("aud") != project:
            raise AuthError("Sign-in failed: the token is for a different Firebase project.")
        if claims.get("iss") != ISSUER.format(project=project):
            raise AuthError("Sign-in failed: the token was not issued by Firebase for this project.")
        sub = claims.get("sub")
        if not isinstance(sub, str) or not sub or len(sub) > 128:
            raise AuthError("Sign-in failed: the token has no valid user id.")
        for name, must_be_past in (("iat", True), ("auth_time", True), ("exp", False)):
            value = claims.get(name)
            if not isinstance(value, (int, float)):
                raise AuthError(f"Sign-in failed: the token has no valid {name}.")
            if must_be_past and value > now + CLOCK_SKEW_S:
                raise AuthError("Sign-in failed: the token is dated in the future.")
            if not must_be_past and value <= now - CLOCK_SKEW_S:
                raise AuthError("Sign-in failed: the token has expired. Sign in again.")
        return claims

    # ---- internals

    def _call(self, action: str, body: dict) -> dict:
        url = IDENTITY_URL.format(action=action, key=self.config.api_key)
        status, data = self._post(url, body)
        if status == 200:
            return data
        raise AuthError(_message(data, status))

    def _signed_in(self, data: dict) -> SignedIn:
        claims = self.verify_id_token(data.get("idToken", ""))
        uid = claims["sub"]
        if data.get("localId") and data["localId"] != uid:
            raise AuthError("Sign-in failed: the token does not match the account that signed in.")
        email = claims.get("email") or None
        return SignedIn(uid=uid, email=email.lower() if email else None,
                        email_verified=bool(claims.get("email_verified")))


def _check_email(email: str) -> str:
    email = (email or "").strip()
    if not EMAIL_RE.fullmatch(email) or len(email) > 254:
        raise AuthError(MESSAGES["INVALID_EMAIL"])
    return email


def _message(data: dict, status: int) -> str:
    """Firebase's error body looks like {"error": {"message": "WEAK_PASSWORD : Password should be ..."}}."""
    raw = ((data or {}).get("error") or {}).get("message", "") if isinstance(data, dict) else ""
    code = raw.split(":")[0].strip().split(" ")[0]
    if code in MESSAGES:
        return MESSAGES[code]
    # a wrong key comes back in prose: "API key not valid. Please pass a valid API key."
    if code.startswith("API_KEY") or code == "INVALID_API_KEY" or "api key not valid" in raw.lower():
        return MESSAGES["API_KEY_INVALID"]
    return f"Sign-in failed (Firebase said {code or status}). Try again."
