"""The agent evaluation's scripted cases, once each, so the harness and the cases cannot rot.

The full run (3 repeats, report) is scripts/run_agent_eval.py. Nothing here calls the API: Claude is
the scripted stand-in and the conftest fixture blocks any real key.
"""

import json
from pathlib import Path

import pytest

from eval.harness import run_case, run_newsletter_case

CASES = json.loads((Path(__file__).resolve().parents[1] / "eval" / "cases" / "agent_cases.json")
                   .read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_scripted_case(case, tmp_path):
    run = run_newsletter_case(case, tmp_path) if case.get("kind") == "newsletter" else run_case(case, tmp_path)
    problems = [p for t in run["turns"] for p in t["problems"]]
    assert run["passed"], problems
