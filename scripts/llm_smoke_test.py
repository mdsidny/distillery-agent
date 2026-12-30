"""One real call to claude-opus-5, to confirm escalate_to_llm works end to end with your API key.

    python scripts/llm_smoke_test.py            # spends about $0.01 (hard cap $0.05)

Uses a throwaway memory database with an empty answer cache, so the call is really made, then
compares the live answer with the teacher's stored label for the same headline. Disagreement on one
headline is not an error: the teacher agrees with itself on all three fields about 91% of the time.
Prints the measured cost and latency. Needs ANTHROPIC_API_KEY in the environment or in .env.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from distillery_agent.llm import Escalator, default_client  # noqa: E402
from distillery_agent.memory import Memory  # noqa: E402
from distillery_agent.store import NewsStore  # noqa: E402

UID = "hcb85ec1ece270436"  # "Tiffany -3% after tourism drop impacts results" (2019, test split)


def main() -> int:
    client = default_client()
    if client is None:
        print("No API key: set ANTHROPIC_API_KEY or put it in .env (git-ignored), then re-run.")
        return 1
    store = NewsStore()
    h = store.get([UID])[UID]
    with tempfile.TemporaryDirectory() as tmp:
        mem = Memory(Path(tmp) / "smoke.sqlite")       # empty cache: forces a real call
        mem.open_session("smoke", "smoke-test", cap_usd=0.05)
        r = Escalator(mem, client=client).escalate(UID, h.title, "smoke")
        spent = mem.session("smoke")["spent_usd"]
    print(f"headline : {h.title}")
    print(f"ok       : {r.ok}   source: {r.source}   error: {r.error}")
    print(f"live     : {r.labels}")
    print(f"teacher  : {store.teacher_labels([UID])[UID]}")
    print(f"cost     : ${r.cost_usd:.5f} (ledger ${spent:.5f})   latency {r.latency_ms:,.0f} ms")
    return 0 if r.ok else 1


if __name__ == "__main__":
    sys.exit(main())
