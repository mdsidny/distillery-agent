"""Run the student over the 2018 validation year and the 2019+ test split and save its raw logits.

    python scripts/compute_logits.py

Everything in the evaluation (calibration, routing, cost) is computed from these files, so the slow
part runs once. Writes data/eval/logits_{val,test}.npz (git-ignored).

Before saving it checks that the raw test accuracy equals the accuracy recorded in the checkpoint's
own meta.json, to the last digit. If it does not, the rows, the labels or the weights are not the
ones the checkpoint was scored on, and nothing downstream would be trustworthy.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from distillery_agent import paths  # noqa: E402
from distillery_agent.splits import FIELDS, load_splits  # noqa: E402
from distillery_agent.student import StudentClassifier  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cpu", help="cpu reproduces the recorded scores exactly")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    clf = StudentClassifier.load(paths.CHECKPOINT, device=args.device)
    _, val, test = load_splits(clf.meta)
    paths.EVAL_CACHE.mkdir(parents=True, exist_ok=True)

    for name, frame in (("val", val), ("test", test)):
        t0 = time.perf_counter()
        z = clf.logits(frame["Article_title"].tolist(), batch_size=args.batch_size)
        seconds = time.perf_counter() - t0
        out = {"uid": frame["uid"].to_numpy(dtype=str),
               "ticker": frame["Stock_symbol"].to_numpy(dtype=str),
               "title": frame["Article_title"].to_numpy(dtype=str),
               "checkpoint_sha256": np.array(clf.meta["sha256"]),
               "label_sets": np.array(json.dumps(clf.heads)),
               "seconds": np.array(seconds), "device": np.array(args.device)}
        for field in FIELDS:
            names = clf.heads[field]
            out[f"z_{field}"] = z[field].numpy()
            out[f"y_{field}"] = np.array([names.index(v) for v in frame[field]])
        np.savez_compressed(paths.EVAL_CACHE / f"logits_{name}.npz", **out)
        accs = {f: float((out[f"z_{f}"].argmax(1) == out[f"y_{f}"]).mean()) for f in FIELDS}
        print(f"{name}: {len(frame):,} headlines in {seconds:.0f}s  "
              + "  ".join(f"{f} {a:.4f}" for f, a in accs.items()), flush=True)
        if name == "test":
            recorded = {f: clf.meta["test_scores"][f]["accuracy"] for f in FIELDS}
            exact = all(abs(accs[f] - recorded[f]) < 1e-12 for f in FIELDS)
            print(f"matches the checkpoint's recorded test accuracy exactly: {exact}")
            if not exact:
                print(f"  recorded {recorded}")
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
