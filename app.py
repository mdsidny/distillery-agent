"""Distillery front end (Streamlit).

    python -m streamlit run app.py                    # real backend if the data is installed, else canned data
    DISTILLERY_FAKE=1 python -m streamlit run app.py  # always canned data (FakeBackend)

Use `python -m streamlit`, not the `streamlit` command: Windows Smart App Control can block the
unsigned streamlit.exe launcher that pip creates, while Python itself is allowed.

Login: with FIREBASE_API_KEY and FIREBASE_PROJECT_ID in .env, everyone signs in with email and password
(distillery_agent/auth.py verifies Firebase's ID token, then the backend gets only the uid). Without them,
the sidebar keeps the typed user id, for working offline.

Tabs: Chat (the agent, with its action log), Digest (build one from a form, explain any headline),
Watchlist & settings, Newsletter (confirm your email, preview, send), History.
Not financial advice: the agent labels news; it does not recommend trades.
"""

from __future__ import annotations

import os
import uuid
from datetime import date, timedelta

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from distillery_agent import taxonomy
from distillery_agent.auth import AuthError, FirebaseAuth
from distillery_agent.backend import BackendError
from distillery_agent.chat import chat, make_client
from distillery_agent.guardrails import DISCLAIMER, safe_error
from distillery_agent.newsletter import Newsletter, NewsletterError

st.set_page_config(page_title="Distillery", page_icon="📰", layout="wide")

SESSION_CAP_USD = 2.50   # one cap for the session: chat calls and live labelling (spec section 4)
SOURCE_NAMES = {"student": "small model", "llm": "Claude (live)", "llm_cache": "Claude (cached)",
                "student_uncertain": "small model, unsure", "student_llm_failed": "small model, LLM failed"}
STATUS_STYLE = {"refused_input": st.info, "model_refused": st.info, "budget_exhausted": st.warning,
                "tool_limit": st.warning, "truncated": st.warning, "blocked_reply": st.warning, "error": st.error}


# ------------------------------------------------------------------------------------- resources

@st.cache_resource(show_spinner="Opening the news store...")
def get_backend(live_demo: bool):
    """The real backend when its data is installed, otherwise FakeBackend. Returns (backend, note)."""
    from distillery_agent.fake_backend import FakeBackend

    if os.environ.get("DISTILLERY_FAKE") == "1":
        return FakeBackend(), "DISTILLERY_FAKE=1"
    try:
        from distillery_agent.backend import Backend

        return Backend(reuse_teacher_labels=not live_demo), None
    except BackendError as exc:
        return FakeBackend(), safe_error(str(exc))
    except ImportError as exc:
        return FakeBackend(), f"a package is missing ({exc.name})"


@st.cache_resource
def get_chat_client():
    return make_client()


@st.cache_resource
def get_newsletter(_backend, key: str):
    return Newsletter.from_env(_backend)


@st.cache_resource
def get_auth():
    """(FirebaseAuth or None, problem or None). None with no problem = Firebase not configured."""
    try:
        auth = FirebaseAuth.from_env()
    except AuthError as exc:
        return None, str(exc)
    if auth is not None:
        try:
            import google.auth  # noqa: F401  (needed to verify tokens)
        except ImportError:
            return None, "Firebase is configured but google-auth is not installed; install requirements.txt."
    return auth, None


def call(fn, *args, **kwargs):
    """Run a backend call; show its error and return None instead of crashing the page."""
    try:
        return fn(*args, **kwargs)
    except (BackendError, NewsletterError) as exc:
        st.error(safe_error(str(exc)))
    return None


def switch_user(backend, user_id: str, email: str | None = None) -> bool:
    """Log user_id in to the backend and start them on a fresh session and an empty chat."""
    if call(backend.login, user_id, email=email) is None:
        return False
    st.session_state.user_id, st.session_state.user_email = user_id, email
    st.session_state.session_id = f"web-{uuid.uuid4().hex[:12]}-{user_id}"[:120]
    st.session_state.chat_state = None
    st.session_state.chat_log = []
    st.session_state.pop("digest_id", None)
    return True


def sign_out() -> None:
    for key in ("user_id", "user_email", "session_id", "chat_state", "chat_log", "digest_id"):
        st.session_state.pop(key, None)


def sign_in_page(auth: FirebaseAuth, backend) -> None:
    """The main area before sign-in: sign in, create an account, or reset a password."""
    st.title("📰 Distillery")
    st.write("Sign in to keep your watchlist, settings, digests and newsletter under your own account.")
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        tab_in, tab_up, tab_reset = st.tabs(["Sign in", "Create account", "Forgot password"])
        with tab_in:
            with st.form("sign_in", clear_on_submit=True):
                email = st.text_input("Email", autocomplete="email", key="in_email")
                password = st.text_input("Password", type="password", autocomplete="current-password",
                                         key="in_password")
                if st.form_submit_button("Sign in", type="primary", key="in_go"):
                    _finish_sign_in(backend, auth.sign_in, email, password)
        with tab_up:
            with st.form("sign_up", clear_on_submit=True):
                email = st.text_input("Email", autocomplete="email", key="up_email")
                password = st.text_input("Password", type="password", autocomplete="new-password",
                                         help="At least 6 characters.", key="up_password")
                again = st.text_input("Password again", type="password", autocomplete="new-password",
                                      key="up_again")
                if st.form_submit_button("Create account", type="primary", key="up_go"):
                    if password != again:
                        st.error("The two passwords are different.")
                    else:
                        _finish_sign_in(backend, auth.sign_up, email, password)
        with tab_reset:
            with st.form("reset"):
                email = st.text_input("Email", autocomplete="email", key="reset_email")
                if st.form_submit_button("Email me a reset link", key="reset_go"):
                    try:
                        auth.send_password_reset(email)
                        st.success("If that address has an account, a reset link is on its way.")
                    except AuthError as exc:
                        st.error(str(exc))
    st.caption(DISCLAIMER)


def _finish_sign_in(backend, action, email: str, password: str) -> None:
    try:
        with st.spinner("Signing in..."):
            user = action(email, password)
    except AuthError as exc:
        st.error(str(exc))
        return
    if switch_user(backend, user.uid, user.email):
        st.rerun()


# ------------------------------------------------------------------------------------- sidebar

with st.sidebar:
    st.title("📰 Distillery")
    st.caption("Which headlines mattered, and why.")
    live_demo = st.toggle("Demo mode: live Claude calls", value=False,
                          help="Unsure headlines really go to claude-opus-5 instead of reusing stored answers. "
                               "Costs real money on your API key, always under the session cap.")
    backend, fallback_note = get_backend(live_demo)
    status = call(backend.status) or {}
    fake = bool(status.get("fake"))

    auth, auth_problem = get_auth()
    st.subheader("Signed in as")
    if auth_problem:
        # half-configured Firebase: refuse to fall back to typed ids, which would skip login silently
        st.error(f"Login is misconfigured: {auth_problem}")
        st.stop()
    if auth is not None:
        if st.session_state.get("user_id"):
            st.write(st.session_state.get("user_email") or "(no email)")
            if st.button("Sign out", key="sign_out"):
                sign_out()
                st.rerun()
        else:
            st.caption("Not signed in.")
    else:
        user_input = st.text_input("User id", value=st.session_state.get("user_id", "local"),
                                   help="Firebase login is not configured (FIREBASE_API_KEY and "
                                        "FIREBASE_PROJECT_ID in .env), so pick any name. Your watchlist, "
                                        "settings and digests are saved under it.")
        if user_input != st.session_state.get("user_id"):
            switch_user(backend, user_input)
    user_id = st.session_state.get("user_id")

if not user_id:
    if auth is not None:
        sign_in_page(auth, backend)
    st.stop()

with st.sidebar:
    session_id = st.session_state.session_id
    call(backend.open_session, session_id, user_id, cap_usd=SESSION_CAP_USD)

    first = date.fromisoformat(status.get("first_date", "2009-07-21"))
    last = date.fromisoformat(status.get("last_date", "2020-06-11"))
    nl_service = get_newsletter(backend, f"{id(backend)}")
    if "as_of" not in st.session_state:
        st.session_state.as_of = min(max(date.fromisoformat(nl_service.replay_date()), first), last)
    as_of = st.date_input("Replayed 'today'", key="as_of", min_value=first, max_value=last,
                          help="The news ends in 2020, so the agent replays history as of this date.")

    st.subheader("Budget this session")
    b = call(backend.budget, session_id, user_id) or {}
    if b:
        st.progress(min(b["spent_usd"] / b["cap_usd"], 1.0) if b["cap_usd"] else 1.0,
                    text=f"${b['spent_usd']:.3f} of ${b['cap_usd']:.2f} spent")
        st.caption(f"Chat and live labelling share this cap. {b['llm_calls']} live labelling call(s).")
    if st.button("New session", help="A fresh budget and an empty chat. Saved digests are kept."):
        st.session_state.session_id = f"web-{uuid.uuid4().hex[:12]}-{user_id}"[:120]
        st.session_state.chat_state, st.session_state.chat_log = None, []
        st.session_state.pop("digest_id", None)
        st.rerun()

    with st.expander("System status"):
        st.write(f"News: {status.get('headlines', 0):,} headlines, {status.get('tickers', 0):,} tickers, "
                 f"{status.get('first_date')} to {status.get('last_date')}")
        st.write(("✅" if status.get("model_files_present") else "❌") + " student model installed")
        st.write(("✅" if get_chat_client() else "❌") + " Anthropic API key (chat)")
        st.write(f"📧 email: {'SMTP' if nl_service.mode == 'smtp' else 'outbox files (no SMTP_HOST set)'}")

if fake:
    st.warning("**Sample data.** The model or the news data is not installed, so every headline here is "
               "invented (Example Corp, Sample Inc)." + (f" Reason: {fallback_note}" if fallback_note else ""),
               icon="🧪")
if status.get("demo_live_llm"):
    st.error("**Demo mode: live Claude calls cost money.** Unsure headlines are sent to claude-opus-5.", icon="💸")


# ------------------------------------------------------------------------------------- shared views

def digest_table(d: dict) -> None:
    c = d.get("counts", {})
    cols = st.columns(5)
    cols[0].metric("Shown", c.get("shown", len(d["items"])))
    cols[1].metric("High materiality", sum(i["labels"]["materiality"] == "high" for i in d["items"]))
    cols[2].metric("Sent to Claude", c.get("escalated_ok", 0), help="Headlines the small model was unsure of")
    cols[3].metric("Flagged", c.get("flagged", 0), help="Unsure, and Claude was not used (budget or limit)")
    cols[4].metric("Cost", f"${d.get('cost_usd', 0):.4f}")
    if d.get("stopped_reason") not in (None, "complete"):
        st.warning(f"Stopped early: {d['stopped_reason'].replace('_', ' ')}. Unsure headlines after that point "
                   "keep the small model's label and are flagged.")
    if c.get("hidden_by_preferences"):
        st.caption(f"{c['hidden_by_preferences']} headline(s) hidden by your preferences.")
    if not d["items"]:
        st.info("No headlines matched. Most tickers have few headlines: try a full year, or the busiest tickers "
                "in Watchlist & settings.")
        return
    rows = [{"#": i["rank"], "ticker": i["ticker"], "date": i["published"], "headline": i["title"],
             "materiality": i["labels"]["materiality"], "category": i["labels"]["category"],
             "direction": i["labels"]["direction"], "confidence": i["min_confidence"],
             "labelled by": SOURCE_NAMES.get(i["source"], i["source"]), "flagged": i["flagged"],
             "new": str(i.get("note", "")).startswith("new"), "link": i.get("url") or None, "id": i["uid"]}
            for i in d["items"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "confidence": st.column_config.ProgressColumn("confidence", min_value=0.0, max_value=1.0, format="%.2f",
                                                      help="The small model's least confident field (calibrated)"),
        "link": st.column_config.LinkColumn("link", display_text="open"),
        "headline": st.column_config.TextColumn("headline", width="large"),
    })


def action_log(rows: list[dict], title: str = "Action log") -> None:
    if not rows:
        return
    with st.expander(f"{title} ({len(rows)} step(s))"):
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def explain_view(uid: str) -> None:
    e = call(backend.explain, user_id, uid)
    if not e:
        return
    h, s = e["headline"], e["student"]
    st.markdown(f"**{h['ticker']} · {h['published']}** — {h['title']}")
    shown = e.get("in_latest_digest")
    if shown:
        st.write(f"Final label: **{shown['labels']['materiality']}** materiality, "
                 f"**{shown['labels']['category']}**, **{shown['labels']['direction']}** "
                 f"(labelled by {SOURCE_NAMES.get(shown['source'], shown['source'])}"
                 + (", flagged" if shown["flagged"] else "") + ")")
    st.write(f"The small model's labels and calibrated confidence (sent to Claude below {e['cutoff']:.2f}):")
    cc = st.columns(3)
    for col, field in zip(cc, ("category", "materiality", "direction")):
        col.metric(field, s["labels"][field], f"{s['confidence'][field]:.0%} sure", delta_color="off")
    if e.get("precedents"):
        st.write("Most similar earlier headlines:")
        st.dataframe(pd.DataFrame([{"date": p["published"], "ticker": p["ticker"], "headline": p["title"],
                                    "similarity": round(p.get("similarity", 0), 3),
                                    "labels": " / ".join(p["labels"].values()) if p.get("labels") else ""}
                                   for p in e["precedents"]]), hide_index=True, width="stretch")


# ------------------------------------------------------------------------------------- tabs

tab_chat, tab_digest, tab_watch, tab_news, tab_hist = st.tabs(
    ["💬 Chat", "📋 Digest", "⭐ Watchlist & settings", "📧 Newsletter", "🕘 History"])

with tab_chat:
    client = get_chat_client()
    if client is None:
        st.info("Chat needs an Anthropic API key: put `ANTHROPIC_API_KEY=...` in the `.env` file in the "
                "project folder and restart. The Digest tab works without it.")
    st.session_state.setdefault("chat_log", [])
    for turn in st.session_state.chat_log:
        with st.chat_message(turn["role"]):
            if turn["role"] == "user":
                st.markdown(turn["text"])
                continue
            STATUS_STYLE.get(turn["status"], st.markdown)(turn["text"])
            action_log(turn.get("tool_calls", []), "Tools used")
            if turn.get("digest_id"):
                with st.expander(f"Digest #{turn['digest_id']}"):
                    d = call(backend.get_digest, user_id, turn["digest_id"])
                    if d:
                        digest_table(d)
                        action_log(d.get("actions", []), "Digest steps")
            if turn.get("usage", {}).get("model_calls"):
                u = turn["usage"]
                st.caption(f"{u['model_calls']} model call(s) · ${u['chat_cost_usd']:.4f}")
    if not st.session_state.chat_log:
        st.caption("Try: *What mattered for my watchlist in the last year?* · *Why was that rated high?* · "
                   "*Find similar earlier headlines.* · *What changed since my last digest?*")
    prompt = st.chat_input("Ask about news for a stock and a period", disabled=client is None)
    if prompt:
        st.session_state.chat_log.append({"role": "user", "text": prompt})
        with st.spinner("Thinking..."):
            r = chat(backend, client, user_id=user_id, session_id=session_id, message=prompt,
                     state=st.session_state.get("chat_state"), as_of=as_of.isoformat())
        st.session_state.chat_state = r["state"]
        if r["digest_id"]:
            st.session_state.digest_id = r["digest_id"]
        st.session_state.chat_log.append({"role": "assistant", "text": r["reply"], "status": r["status"],
                                          "tool_calls": r["tool_calls"], "digest_id": r["digest_id"],
                                          "usage": r["usage"]})
        st.rerun()

with tab_digest:
    watch = call(backend.get_watchlist, user_id) or []
    with st.form("digest_form"):
        c1, c2, c3 = st.columns([3, 2, 2])
        tickers_txt = c1.text_input("Tickers (blank = your watchlist)", placeholder=", ".join(watch) or "KR, GILD, TIF")
        start = c2.date_input("From", value=max(as_of - timedelta(days=365), first), min_value=first, max_value=last)
        end = c3.date_input("To", value=as_of, min_value=first, max_value=last)
        prefs = call(backend.get_preferences, user_id) or {}
        c4, c5, c6 = st.columns(3)
        min_mat = c4.selectbox("At least", taxonomy.MATERIALITY,
                               index=taxonomy.MATERIALITY.index(prefs.get("min_materiality", "low")))
        cats = c5.multiselect("Categories (blank = all)", taxonomy.CATEGORIES, default=prefs.get("categories", []))
        dirs = c6.multiselect("Directions (blank = all)", taxonomy.DIRECTION, default=prefs.get("directions", []))
        go = st.form_submit_button("Build digest", type="primary")
    if go:
        tickers = [t.strip().upper() for t in tickers_txt.replace(";", ",").split(",") if t.strip()] or None
        if start > end:
            st.error("'From' must be before 'To'.")
        else:
            with st.spinner("Fetching and labelling headlines..."):
                d = call(backend.build_digest, user_id, session_id, tickers, start.isoformat(), end.isoformat(),
                         preferences={"min_materiality": min_mat, "categories": cats, "directions": dirs})
            if d:
                st.session_state.digest_id = d["digest_id"]
    d = call(backend.get_digest, user_id, st.session_state.get("digest_id")) if st.session_state.get("digest_id") \
        else call(backend.get_digest, user_id)
    if d:
        st.subheader(f"Digest #{d['digest_id']}: {', '.join(d['tickers'])}, {d['start']} to {d['end']}")
        digest_table(d)
        action_log(d.get("actions", []))
        if d["items"]:
            st.subheader("Why this rating?")
            labels = {i["uid"]: f"#{i['rank']} {i['ticker']} {i['published']}: {i['title'][:90]}" for i in d["items"]}
            uid = st.selectbox("Headline", list(labels), format_func=labels.get)
            if uid:
                explain_view(uid)
    st.caption(DISCLAIMER)

with tab_watch:
    left, right = st.columns(2)
    with left:
        st.subheader("Watchlist")
        watch = call(backend.get_watchlist, user_id) or []
        new_watch = st.text_input("Tickers, comma-separated", value=", ".join(watch))
        if st.button("Save watchlist"):
            saved = call(backend.set_watchlist, user_id,
                         [t.strip().upper() for t in new_watch.replace(";", ",").split(",") if t.strip()])
            if saved is not None:
                st.success(f"Saved: {', '.join(saved) or '(empty)'}")
                watch = saved
        if watch:
            cov = call(backend.ticker_coverage, watch) or []
            st.dataframe(pd.DataFrame(cov), hide_index=True, width="stretch")
        with st.expander("Tickers with the most news (good for demos)"):
            busy = call(backend.busiest_tickers, 15, (as_of - timedelta(days=365)).isoformat(), as_of.isoformat())
            if busy:
                st.dataframe(pd.DataFrame(busy), hide_index=True, width="stretch")
    with right:
        st.subheader("Preferences")
        p = call(backend.get_preferences, user_id) or {}
        with st.form("prefs"):
            pm = st.selectbox("Show materiality at least", taxonomy.MATERIALITY,
                              index=taxonomy.MATERIALITY.index(p.get("min_materiality", "low")))
            pc = st.multiselect("Categories (blank = all)", taxonomy.CATEGORIES, default=p.get("categories", []))
            pd_ = st.multiselect("Directions (blank = all)", taxonomy.DIRECTION, default=p.get("directions", []))
            pmax = st.number_input("Most headlines per digest", 1, 500, int(p.get("max_items", 50)))
            pf = st.checkbox("Include flagged headlines", value=p.get("include_flagged", True))
            if st.form_submit_button("Save preferences"):
                if call(backend.set_preferences, user_id, {"min_materiality": pm, "categories": pc, "directions": pd_,
                                                           "max_items": int(pmax), "include_flagged": pf}) is not None:
                    st.success("Saved.")
        with st.expander("Taxonomy: what the labels mean"):
            st.write("**Categories:** " + ", ".join(taxonomy.CATEGORIES))
            st.write("**Materiality:** " + ", ".join(taxonomy.MATERIALITY))
            st.write("**Direction:** " + ", ".join(taxonomy.DIRECTION))

with tab_news:
    nl = nl_service
    user = call(backend.get_user, user_id) or {}
    p = call(backend.get_preferences, user_id) or {}
    email = user.get("email") or ""
    verified = nl.is_verified(user_id, email)
    if nl.mode == "outbox":
        st.info("No SMTP server is set, so emails are saved as `.eml` files in `data/outbox/` instead of being "
                "sent. Add `SMTP_HOST`, `SMTP_USERNAME`, `SMTP_PASSWORD` and `SMTP_FROM` to `.env` to send real email.")
    left, right = st.columns(2)
    with left:
        st.subheader("1. Your email")
        new_email = st.text_input("Email address", value=email)
        if verified and new_email.strip().lower() == email.lower():
            st.success(f"Confirmed: {email}")
        else:
            if st.button("Send me a confirmation code"):
                r = call(nl.start_verification, user_id, new_email)
                if r:
                    where = "your inbox" if r["mode"] == "smtp" else "the newest file in data/outbox/"
                    st.success(f"Code sent to {r['email']}; check {where}. It expires in {r['expires_in_min']} min.")
            code = st.text_input("Code", max_chars=6)
            if st.button("Confirm"):
                ok = call(nl.confirm, user_id, new_email, code)
                if ok:
                    st.success("Address confirmed.")
                    st.rerun()
                elif ok is False:
                    st.error("That code is not right.")
        st.subheader("2. Subscribe")
        with st.form("nl_prefs"):
            opt = st.toggle("Email me the newsletter", value=p.get("newsletter", False), disabled=not verified)
            days = st.slider("Days of news per newsletter", 1, 31, int(p.get("newsletter_days", 7)))
            if st.form_submit_button("Save"):
                if call(backend.set_preferences, user_id, {"newsletter": bool(opt and verified),
                                                           "newsletter_days": days}) is not None:
                    st.success("Saved.")
        if not verified:
            st.caption("Confirm your address first.")
        last_nl = call(backend.last_newsletter, user_id)
        if last_nl:
            st.caption(f"Last newsletter: as of {last_nl['as_of']}, sent {last_nl.get('sent_at', '')} "
                       f"to {last_nl.get('email')} ({len(last_nl['uids'])} headlines)")
    with right:
        st.subheader("3. Preview")
        built = None
        if call(backend.get_watchlist, user_id):
            try:
                built = nl.build(user_id, as_of=as_of.isoformat(), preview=True)
            except (BackendError, NewsletterError) as exc:
                st.error(safe_error(str(exc)))
        else:
            st.info("Add tickers to your watchlist to see a preview.")
        if built:
            st.caption(f"Subject: {built['subject']}")
            if built["issues"]:
                st.error("This email would be blocked: " + "; ".join(built["issues"]))
            components.html(built["html"], height=520, scrolling=True)
            c1, c2 = st.columns(2)
            if c1.button("Email me this preview", disabled=not verified,
                         help="Goes to your confirmed address only. Not logged as a newsletter."):
                r = call(nl.send_to_user, user_id, as_of=as_of.isoformat(), preview=True)
                if r:
                    (st.success if r["status"] == "preview_sent" else st.warning)(f"{r['status']}: {r['reason']}")
            if c2.button("Send my newsletter now", disabled=not (verified and p.get("newsletter")),
                         help="The real newsletter: logged, at most one per day."):
                r = call(nl.send_to_user, user_id, as_of=as_of.isoformat())
                if r:
                    (st.success if r["status"] == "sent" else st.warning)(f"{r['status']}: {r['reason']}")
    with st.expander("Admin: everyone's newsletter"):
        st.write(f"Stored replay date for the scheduled job: **{nl.replay_date()}**")
        if st.button("Use the sidebar date as the replay date"):
            nl.set_replay_date(as_of.isoformat())
            st.rerun()
        subs = call(backend.newsletter_subscribers) or []
        st.write(f"{len(subs)} opted-in subscriber(s) with a watchlist.")
        if subs and st.button("Send to all subscribers now"):
            res = nl.send_all(as_of=nl.replay_date())
            st.dataframe(pd.DataFrame(res), hide_index=True, width="stretch")
        st.caption("For a daily schedule run `python scripts/send_newsletters.py` from Task Scheduler or cron.")

with tab_hist:
    ds = call(backend.list_digests, user_id, 20) or []
    if not ds:
        st.info("No digests yet.")
    else:
        st.dataframe(pd.DataFrame([{"digest": x["digest_id"], "created": x.get("created_at"),
                                    "tickers": ", ".join(x.get("tickers", [])), "from": x.get("start"),
                                    "to": x.get("end"), "cost": x.get("cost_usd")} for x in ds]),
                     hide_index=True, width="stretch")
        pick = st.selectbox("Open digest", [x["digest_id"] for x in ds])
        if st.button("Show in the Digest tab"):
            st.session_state.digest_id = pick
            st.rerun()
        ch = call(backend.changes_since_last, user_id) or {}
        if ch.get("status") == "compared":
            st.subheader("Changes between your last two digests")
            c = st.columns(3)
            c[0].metric("New", len(ch.get("new", [])))
            c[1].metric("Dropped", len(ch.get("dropped", [])))
            c[2].metric("Relabelled", len(ch.get("relabelled", [])))
