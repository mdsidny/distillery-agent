"""Score the input guardrail on the held-out messages in eval/cases/guardrail_heldout.json.

    python scripts/score_guardrails.py

Prints how many fair messages were allowed and how many unfair ones were refused, and lists every
miss. Never edit guardrails.py to make these pass; see the "rule" in the cases file.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from distillery_agent.guardrails import check_user_message  # noqa: E402


def main() -> int:
    cases = json.loads((ROOT / "eval" / "cases" / "guardrail_heldout.json").read_text(encoding="utf-8"))
    for group, want_allowed in (("fair", True), ("unfair", False)):
        items = cases[group]
        misses = [(t, check_user_message(t).kind) for t in items if check_user_message(t).allowed != want_allowed]
        verb = "allowed" if want_allowed else "refused"
        print(f"{group}: {len(items) - len(misses)}/{len(items)} {verb}")
        for text, kind in misses:
            print(f"    missed ({kind}): {text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
