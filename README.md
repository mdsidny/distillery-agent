# Distillery Agent

**An agent that finds the financial news headlines that matter for your stocks, and explains why.**

You give it a list of stocks and a period. It rates each headline by category, materiality (how much it
matters) and direction (good or bad news), ranks them, and explains any rating when you ask.

**The problem:** asking a large AI model about every headline costs money each time. **Our answer:** a
small model we trained reads every headline for free. A large model (Claude) reads only the ones the small
model is unsure of. This cuts the cost by about 80%, from $2.299 to $0.458 per 1,000 headlines.

## Team and roles
Team project by Md Siddique, Ron, Elijah and Lookman. My part (Md): most of the backend.

| Who | Built |
|---|---|
| Md | News store, digest and routing, memory, similarity search, confidence calibration, tools, chat (from Ron's spec), backend evaluation |
| Ron | Small model loader, guardrails, chat spec, agent evaluation, design document |
| Elijah | Front end, newsletter email |
| Lookman | Login |

## Key results
Tested on 8,591 headlines from 2019 onward, which the small model never trained on.

| | Small model alone | **This agent** | Large model alone |
|---|---|---|---|
| Cost per 1,000 headlines | $0 | **$0.458** | $2.299 |
| All three labels agree with the large model | 67.4% | **78.7%** | 90.8% |

*About the 78.7%: it is self-consistency-adjusted. Asked the same headline twice, the large model gives the
same three labels only 90.8% of the time. So we count each headline sent to it as 90.8% right, not 100%. If
we counted them all as right, the score would be 80.5%, which is the upper bound.*

- Only **19.9%** of headlines go to the large model.
- The large model agrees with *itself* 90.8% of the time, so that is the realistic ceiling.
- All **51** scripted agent cases pass, 3 times each. They include 18 attacks. With the real Claude, 24 of 24 runs pass.

Full reports: [backend](results/backend_eval.md) and [agent](results/agent_eval.md).

## Data and model
| | |
|---|---|
| **Data** | 43,296 public financial headlines from FNSPID, from 2009-07-21 to 2020-06-11 |
| **Labels** | Made by `claude-opus-5`. *Category:* what kind of news, one of ten, such as merger, earnings or legal. *Materiality:* how much it could move the stock (low, medium or high). *Direction:* good news (bull), bad news (bear) or neutral |
| **Model** | FinBERT, fine-tuned to copy those labels. This is called distillation |
| **Split by year** | Training: 2009 to 2017. Validation: 2018 (5,953 headlines). Testing: 2019 to 2020 (8,591 headlines). Near-duplicate headlines were removed first |
| **Speed and size** | About 23 ms per headline on a laptop CPU (Apple M4). The model file is 419 MB |
| **Where it was trained** | In the pipeline repository, Ron074/distillery-news |
| **Not in this repo** | The headline text and the trained model |

## Try it in demo mode (Mac/Linux)
Demo mode uses made-up sample headlines. It needs no model, no data files and no API key. You need Python
3.11 or newer. In a terminal, in the project folder:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
DISTILLERY_FAKE=1 .venv/bin/python -m streamlit run app.py
```

Open http://localhost:8501. In the **Digest** tab, type `KR, GILD` and click **Build digest**. The Digest,
Watchlist and Newsletter tabs work in demo mode. Chat also needs an Anthropic API key in `.env`. Press
Ctrl+C in the terminal to stop the app.

For the full version, Windows, login and email, see [docs/SETUP.md](docs/SETUP.md). The trained model is
available on request (see
[Getting the data and the weights](docs/SETUP.md#getting-the-data-and-the-weights)).

## Folder guide
| Path | What it is |
|---|---|
| [app.py](app.py) | The web page (Streamlit) |
| [distillery_agent/](distillery_agent) | The agent's code |
| &nbsp;&nbsp;[backend.py](distillery_agent/backend.py) | The one object the app talks to |
| &nbsp;&nbsp;[digest.py](distillery_agent/digest.py) | Fetch, label, route, rank and save |
| &nbsp;&nbsp;[chat.py](distillery_agent/chat.py) | One chat message in, one checked reply out |
| &nbsp;&nbsp;[tools.py](distillery_agent/tools.py) | The tools Claude can call, and their checks |
| &nbsp;&nbsp;[llm.py](distillery_agent/llm.py) | Asks the large model, under a dollar cap |
| &nbsp;&nbsp;[student.py](distillery_agent/student.py), [classifier.py](distillery_agent/classifier.py) | Load and run the small model |
| &nbsp;&nbsp;[calibration.py](distillery_agent/calibration.py) | Corrects the small model's confidence and sets the cutoff |
| &nbsp;&nbsp;[store.py](distillery_agent/store.py), [memory.py](distillery_agent/memory.py) | News database; user data, budget and caches |
| &nbsp;&nbsp;[similar.py](distillery_agent/similar.py) | Finds similar past headlines |
| &nbsp;&nbsp;[guardrails.py](distillery_agent/guardrails.py) | Checks messages, replies and emails |
| &nbsp;&nbsp;[newsletter.py](distillery_agent/newsletter.py), [auth.py](distillery_agent/auth.py) | Newsletter email; login |
| [tests/](tests) | Unit tests, all offline |
| [eval/](eval) | Test cases for the whole agent, including attacks |
| [scripts/](scripts) | Setup check, evaluations and newsletter sender |
| [results/](results) | Saved evaluation reports |
| [data/labels/](data/labels) | The large model's labels, used to train the small model |
| [docs/](docs) | Setup guide, interfaces and design document |

## How it works
1. **Fetch** the headlines for your stocks and dates.
2. **Label** each one with the small model, which also gives a confidence.
3. **Route.** If its least confident label is below the cutoff (0.565), the headline goes to the large model.
4. **Stay on budget.** The most a call could cost is reserved first. If it does not fit under the cap, no
   call is made. The headline keeps the small model's label and is flagged.
5. **Rank and save** the digest, with the most important headlines first.

In chat, Claude picks the tools, but code enforces the budget, permissions and safety checks.

This repository builds the agent around the small model: the tools, memory, routing, guardrails, front end
and evaluation. How well the model matches its teacher is covered in the pipeline repository.

More: [design document](docs/design/design_doc.md), with the flow graph and threat model, and
[real chat transcripts](docs/design/transcripts.md).

## Run the tests
After the demo mode install:

```bash
.venv/bin/python -m pytest -q
```

This runs 329 tests offline. They need no API key and cost nothing.

## Limits and next steps
- **Old news only.** It replays headlines from 2009-07-21 to 2020-06-11. There is no live news.
- **It is compared with the large model, not with the truth.** The large model can be wrong too.
- **The first message filter misses some attacks.** It refused 3 of 10 new attack messages, and later
  checks stopped 6 more, so 9 of 10 were stopped. *Next:* a cheap Claude-based filter.
- **Digests can include news after the replayed "today".** *Next:* limit the end date in code.
- **It runs on one laptop with one API key.** *Next:* per-user spending limits before hosting it.

## Dataset credit
The headline text is a sample of FNSPID (Z. Dong, X. Fan, Z. Peng, *FNSPID: A Comprehensive Financial News
Dataset in Time Series*, [arXiv:2402.06698](https://arxiv.org/abs/2402.06698), 2024;
[dataset page](https://huggingface.co/datasets/Zihan1004/FNSPID)), released under **CC BY-NC 4.0**: it may
be shared for non-commercial use with credit to its authors, and commercial use needs their permission. Our
sample is not included in this repository.

**Not financial advice.** This is a research and educational tool. The agent labels news; it does not
recommend trades.
