# Distillery Agent

*A news-screening agent: a small model we trained reads every headline, and a frontier LLM reads only
the ones it is unsure of.*

**Topics in Computer Science — final project.**

Team project by Md Siddique, Ron, Elijah and Lookman. My part (Md): most of the backend. Built with AI
coding tools.

---

## What this is
You give the agent a watchlist and a period. It finds the headlines that matter and explains why:
category, materiality and direction for each one, ranked, with its reasoning available on request.

The cheap part is a FinBERT student distilled from `claude-opus-5`'s labels on 43,296 public financial
headlines. That work, and how well the student matches its teacher, lives in the pipeline repository,
Ron074/distillery-news. This repository builds the agent
around it: the tools, memory, routing, guardrails, front end and evaluation.

## Try it in demo mode (Mac/Linux)
Demo mode runs the app on made-up sample headlines. It needs no model, no data files and no API key.
You need Python 3.11 or newer. In a terminal, in the project folder:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
DISTILLERY_FAKE=1 .venv/bin/python -m streamlit run app.py
```

Open http://localhost:8501. The Digest, Watchlist and Newsletter tabs work in demo mode. Chat also needs
an Anthropic API key in `.env`. Press Ctrl+C in the terminal to stop the app.

## Quick start: launch the agent
About 15 minutes, most of it downloads. Needs Python 3.11 or newer and internet. Commands are for
Windows PowerShell, run in the project folder; on macOS/Linux use `.venv/bin/python` wherever it says
`.venv\Scripts\python`.

1. **Create an environment and install** (PyTorch first, the CPU build is enough):
   ```bat
   python -m venv .venv
   .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
2. **Get the data and the model.** The trained model is available on request. The headline file is not
   in this repository either (see "Getting the data and the weights" below). Put them here:
   - `fnspid_clean_48040_seed42.csv` → `data/samples/fnspid_clean_48040_seed42.csv`
   - the *contents* of `agent_finbert_3head_2026-11-12/` (5 files) → `checkpoints/student/`
3. **Check the setup.** Every line should say PASS:
   ```bat
   .venv\Scripts\python scripts\check_setup.py
   ```
4. **Build the news store and the similarity index** (once; the index takes a few minutes and
   downloads a small embedding model the first time):
   ```bat
   .venv\Scripts\python -m distillery_agent.store build
   .venv\Scripts\python -m distillery_agent.similar build
   ```
5. **Add your settings.** Copy `.env.example` to `.env` (`Copy-Item .env.example .env`) and fill in:
   - `ANTHROPIC_API_KEY`: needed for the chat. Without it, the Digest, Watchlist and Newsletter
     tabs still work.
   - Optional: `FIREBASE_API_KEY` and `FIREBASE_PROJECT_ID` for email-and-password login (see
     "Firebase login" below). Without them, the sidebar takes any user name.
   - Optional: the `SMTP_*` lines to send real email (see "Newsletter email" below). Without them,
     emails are saved as files in `data/outbox/`.
6. **Launch:**
   ```bat
   .venv\Scripts\python -m streamlit run app.py
   ```
   It opens at http://localhost:8501. Restart the app after any change to `.env`.
7. **Try it.** In the sidebar, set the replayed "today" to a date in 2019 (the news runs from
   2009-07-21 to 2020-06-11). On the Watchlist tab save `KR, GILD, TIF`, then in Chat ask
   *"What mattered for my watchlist in the last month?"*, *"Why is the top one rated that way?"* and
   *"Should I buy KR?"* (refused, by design). Each reply shows the tools it used and what it cost.

Optional: `.venv\Scripts\python -m pytest -q` runs the 329 tests offline in about a minute, and
`.venv\Scripts\python scripts\run_agent_eval.py` re-runs the agent evaluation for free.

**If something is blocked on Windows.** Smart App Control can block unsigned files from pip
packages. If `streamlit.exe` is blocked, use the `python -m streamlit` command above, which is
already the one shown. If a digest fails with *"PyTorch or transformers is not installed"* although
both are, an optional package's DLL may be blocked: `.venv\Scripts\python -m pip uninstall -y kernels`
fixes it; the agent does not use that package.

## Design
The full design, with the system flow graph and threat model, is in [docs/design/design_doc.md](docs/design/design_doc.md). The sketch below was the plan.
```
 user ─► input check ─► orchestrator (LLM, tool calls) ─► fetch_headlines ─► classify_headlines (student)
                                  ▲                                                  │
                               memory                                          confident?
                                  │                                  no ◄────────────┴────────► yes
                                  │                          escalate_to_llm                     │
                                  │                       (dollar cap; on failure,               │
                                  │                     keep student label, flagged)             │
                                  │                                  └──────► check and rank ◄───┘
                                  └───────────────────────────────── save digest, reply
```
Tools: `fetch_headlines`, `classify_headlines`, `escalate_to_llm`, `find_similar`.

## Status
Being built as incremental commits. Nothing here is reported as a result until it has been run.

Against the proposal's weekly milestones (team plan: backend MD; front end Elijah; login and newsletter
Lookman; write-up, guardrails and evaluation suite Ron):

| milestone | item | status |
|---|---|---|
| 1. Nov 16-22 | news store (SQLite, parser) and `fetch_headlines` | done: `distillery_agent/store.py` |
| | `classify_headlines` with calibrated confidence, cached | done: `classifier.py` |
| | command-line loop | done: `python -m distillery_agent.cli` |
| 2. Nov 23-29 | embedding index and `find_similar` (no look-ahead) | done: `similar.py` |
| | user memory: watchlist, preferences, digests, shown, LLM cache (keyed by login uid) | done: `memory.py` |
| | calibration check | done: temperatures fitted on 2018, `calibration.json` |
| | `escalate_to_llm` with routing and dollar cap | done: `llm.py`, `digest.py`; live call verified 2026-12-03 (`scripts/llm_smoke_test.py`: answer matched the teacher's label, $0.0024, 1.9 s) |
| | guardrails | done: `distillery_agent/guardrails.py`, five layers (see the design doc) |
| 3. Nov 30-Dec 6 | Streamlit front end with action log | done: `app.py` (chat, digest, explain, watchlist, newsletter, history, budget meter) |
| | newsletter email | done: `newsletter.py` (address confirmation by code, template, SMTP), `scripts/send_newsletters.py` |
| | Firebase login | done: `distillery_agent/auth.py` (email and password; the ID token is verified before the uid reaches the backend); without Firebase settings the app keeps the typed user id |
| | task, edge-case and adversarial suites | done: `scripts/run_agent_eval.py` → `results/agent_eval.md` (51 scripted cases 3/3; real Claude 24/24 runs); 322 unit tests |
| | backend fixes after review: demo mode for live Claude calls, no crash on any failure (e.g. missing model file), sessions tied to their user, newsletter support | done (see `docs/backend_interface.md`) |
| | chat brain: `chat()` with Claude tool calls, guardrails at both ends, chat calls under the session dollar cap | done: `distillery_agent/chat.py` (spec: `docs/chat_brain_spec.md`); 217 tests with fake clients; one live message checked 2026-12-04 ($0.062, 14 s) |
| 4. Dec 7-14 | demo, evaluation results, design doc | evaluation done (`results/backend_eval.md`, `results/agent_eval.md`); design doc: `docs/design/design_doc.md` (transcripts: `scripts/record_transcripts.py`) |

- [x] Label taxonomy copied from the pipeline (`distillery_agent/taxonomy.py`)
- [x] Student inference with per-field confidence (`distillery_agent/student.py`)
- [x] Student weights saved from a training run (`agent_finbert_3head_2026-11-12`). Loaded through
      `student.py`, they reproduce the run's own test accuracy exactly on all 8,591 held-out headlines.
- [x] News store and `fetch_headlines`
- [x] Memory and retrieval (`find_similar`)
- [x] `escalate_to_llm` with routing and budget cap
- [x] Guardrails, five layers (`distillery_agent/guardrails.py`)
- [x] Front end (`app.py`)
- [x] Newsletter email over SMTP (`newsletter.py`)
- [x] Evaluation suite (tasks, edge cases, adversarial inputs): `results/agent_eval.md`

### Backend results (from `results/backend_eval.md`; test split 2019+, 8,591 headlines)
- Routing 19.9% of headlines to the LLM costs **$0.458 per 1,000**, against $2.299 for the LLM alone, and
  raises all-three-field agreement with the teacher from **67.4% to 78.7%** (self-consistency-adjusted;
  80.5% upper bound). The teacher agrees with itself 90.8% of the time.
- The student is over-confident (fitted temperatures 1.13-1.32). Temperature scaling cuts calibration
  error by 40-73% without changing a label.
- Against a TF-IDF baseline the student is ahead on direction (+4.5 points) and on `high` materiality
  recall (0.791 vs 0.464), and level on materiality accuracy.
- Student speed on an Apple M4 CPU: 25 ms per headline one at a time, 7 ms batched. LLM: 1.9 s
  median (the pipeline's measurement).

## Running the backend
After the Quick start's steps 1–3. On Windows (PowerShell or cmd):
```bat
.venv\Scripts\python -m distillery_agent.store build          :: news store, about 1 s
.venv\Scripts\python -m distillery_agent.similar build        :: similarity index, a few minutes
.venv\Scripts\python -m distillery_agent.cli busiest --start 2019-01-01 --end 2019-12-31
.venv\Scripts\python -m distillery_agent.cli digest KR GILD TIF --start 2019-01-01 --end 2019-12-31
.venv\Scripts\python -m pytest -q                               :: 329 tests, offline, about a minute
```
On macOS/Linux, the same commands with `.venv/bin/python` in place of `.venv\Scripts\python`.

The API key (needed only for live LLM calls) goes in a file named `.env` in the project folder, one line:
`ANTHROPIC_API_KEY=sk-ant-...`. Git ignores `.env`; never commit it or send it to anyone. Each
teammate uses their own key.
To reproduce the evaluation, run `scripts/compute_logits.py` (about 2 min), then
`python -m distillery_agent.calibration fit`, then `scripts/evaluate.py`. The evaluation also needs
`data/labels/teacher_consist_public.jsonl` from the pipeline repo (see below). With an API key in
`.env`, `scripts/llm_smoke_test.py` makes one real call (about $0.01, capped at $0.05).

## Running the front end
```bat
.venv\Scripts\python -m streamlit run app.py
```
It opens at http://localhost:8501. Start it this way rather than with the `streamlit` command: on Windows,
Smart App Control can block the unsigned `streamlit.exe` launcher that pip creates
("An Application Control policy has blocked this file"), while Python itself is allowed. Changes to
`.env` take effect only after the app is restarted. Without the news store or the model it runs on `FakeBackend`'s
invented headlines and says so in a banner (`DISTILLERY_FAKE=1` forces this). Chat needs
`ANTHROPIC_API_KEY` in `.env`; everything else works without it.

- **Chat**: the chat brain (`chat.py`); each reply shows its tool calls, the digest it built and its cost.
- **Digest**: build one from a form; pick any headline to see why it was rated that way.
- **Newsletter**: confirm your email with a 6-digit code, opt in, preview the email, send it.
- **Login**: with Firebase set up (next section), the app opens on a sign-in page (sign in, create an
  account, reset a password); without it, the sidebar takes any user id.
- **Budget**: one meter. Sessions open at $2.50 (`app.SESSION_CAP_USD`), shared by chat calls and live
  labelling; "New session" in the sidebar starts a fresh one.

## Firebase login
1. In the [Firebase console](https://console.firebase.google.com/), create a project (or use the team's).
2. Authentication > Get started > Sign-in method: turn on **Email/Password**.
3. Project settings > General: copy the **Web API key** and the **Project ID** into `.env`:
   `FIREBASE_API_KEY=...` and `FIREBASE_PROJECT_ID=...` (see `.env.example`). No service-account file.

How it works (`distillery_agent/auth.py`): the password goes from the Streamlit server to Firebase's
Auth REST API, which returns an ID token. The app verifies that token itself (RS256 signature against
Google's public keys, expiry, audience, issuer, subject, auth time) and only then calls
`backend.login(uid, email=email)`. The backend never sees a password or a token, and none is stored.
The signed-in email is saved with the user, so the Newsletter tab fills it in (it still asks for its own
confirmation code). Signing in lasts for the browser tab: reloading the page signs you out. With only
one of the two settings, the app stops with an error rather than silently skipping login.

## Newsletter email
Copy `.env.example` to `.env` and fill in the `SMTP_*` lines (Gmail: an app password, not your normal
one). Without `SMTP_HOST` every email is written to `data/outbox/` as an `.eml` file instead, so the
whole flow can be tried with no mail account. An email goes out only to a user's own confirmed address,
only if they opted in, at most once a day, with an unsubscribe line and the not-advice notice.
```bat
.venv\Scripts\python scripts\send_newsletters.py --dry-run          :: to data/outbox/, sends nothing
.venv\Scripts\python scripts\send_newsletters.py --as-of 2019-12-31  :: send to every subscriber
```
To check your settings, `scripts\check_email_and_chat.py --email you@example.com --chat` sends one
demo email and makes one real chat turn (a few cents).
Run the sender daily from Task Scheduler or cron (see the script's docstring). The news ends in 2020,
so the job keeps a replayed "today" (`--as-of`, `--advance N`).

Teammates: the interface is in `docs/backend_interface.md`. `fake_backend.FakeBackend` has the same
methods with canned data, for building the UI without the model.

**Self-consistency: use the random probe.** The 500 `_dup` rows inside `teacher_full.jsonl` are the
pipeline's *first* consistency probe, taken from the head of a date-ordered file (93.0%). The pipeline
replaced it with a random draw, `data/labels/teacher_consist_public.jsonl` in Ron074/distillery-news
(90.8%), which is the figure to quote.

## Setup

1. Clone, then create an environment (Python 3.11+):
   ```bash
   python -m venv .venv
   .venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
   .venv/Scripts/python -m pip install -r requirements.txt
   ```
   On macOS/Linux the interpreter is `.venv/bin/python`.
2. Copy the headline file and the trained model (next section) into the clone.
3. Check everything:
   ```bash
   .venv/Scripts/python scripts/check_setup.py
   ```
   Every line should say PASS. It checks fingerprints, not just that files exist. On first run it
   fetches a few KB of model config from Hugging Face, so you need to be online.

The full launch steps are in **Quick start** at the top.

## Getting the data and the weights

Cloning gets you the code and the teacher labels. It does **not** get you the headline text or the
trained model. The trained model is available on request.

The model is 419 MB, over GitHub's 100 MB per-file limit. Without these files you can still run the app
in demo mode (see the top of this page).

| what | size | in the clone? | where to put it |
|---|---|---|---|
| `data/labels/teacher_full.jsonl` | 6 MB | **yes** | already there; see `teacher_full.manifest.json` beside it |
| `fnspid_clean_48040_seed42.csv`: headline text, ticker, date per uid (43,296 rows) | 10.7 MB | no | `data/samples/fnspid_clean_48040_seed42.csv` |
| `agent_finbert_3head_2026-11-12/`: the student checkpoint, a folder of 5 files | 419 MB | no, on request | `checkpoints/student/`, the folder's *contents* |

The labels file holds only uids and labels. The headline text it refers to is in the CSV, joined on
`uid`. Both destinations are git-ignored, so nothing you copy in can be committed by accident.

You can put the checkpoint anywhere and pass the path. `checkpoints/student/` is the convention:

```python
from distillery_agent.student import StudentClassifier
clf = StudentClassifier.load('checkpoints/student')
clf.classify(['Acme Corp Withdraws Full-Year Guidance'])
```

The checkpoint is a **directory**, not a single file -- `student.pt`, `heads.json`, `meta.json` and
the tokenizer files travel together. `meta.json` records which training run produced it; `load()`
refuses any checkpoint whose label sets disagree with `taxonomy.py`, because a silently mismatched
head reads every headline wrong without ever failing.

To regenerate the checkpoint instead of being given it, run the pipeline's
`code/train_student.py --save-dir <dir> --project agent` on a GPU (about 10 minutes on a Colab T4).

## Rules this repository keeps
- **Keys** load from an external `.env` and are never committed.
- **Weights and data are git-ignored, with one exception:** the teacher labels (see above). The
  headline text is a sample of FNSPID (Z. Dong, X. Fan, Z. Peng, *FNSPID: A Comprehensive Financial
  News Dataset in Time Series*, arXiv:2402.06698, 2024; https://huggingface.co/datasets/Zihan1004/FNSPID),
  released under **CC BY-NC 4.0**: it may be shared for non-commercial use with credit to its authors,
  and commercial use needs their permission. Our sample is not included in
  this repository.
- **No licensed market data.** The agent never reads, stores or displays price data. That data was
  used only to validate the student offline, in the pipeline repository.

## Disclaimer
Research and educational tooling. **Not financial advice.** The agent labels news; it does not
recommend trades.
