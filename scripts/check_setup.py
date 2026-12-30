"""Check that a fresh clone has everything the agent needs, and that each piece is the right one.

    python scripts/check_setup.py
    python scripts/check_setup.py --headlines <path to csv> --checkpoint <path to checkpoint dir>

Run it once after cloning and copying the two files from the shared Drive folder. Every check
compares against a recorded fingerprint, not just "the file exists", because a stale or partial copy
is the failure that looks fine until a number comes out wrong.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Fingerprint of the headline text the labels were made from (pipeline sample, seed 42).
HEADLINES_SHA256 = "102668c754812b06d0e4495d2a685b5f1110111a4237805d16766a0e57d121aa"
HEADLINES_ROWS = 43_296
DUP_SUFFIX = "_dup"  # the teacher self-consistency repeats; see the labels manifest

results: list[tuple[bool, str]] = []


def check(ok: bool, what: str) -> bool:
    results.append((ok, what))
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}")
    return ok


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(path: Path) -> str:
    """sha256 of a text file with CRLF read as LF. Git stores the labels with LF, but a Windows
    checkout with core.autocrlf=true writes CRLF, so hashing raw bytes would pass on one OS and
    fail on the other for the same labels. The manifest records the LF hash."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--headlines", type=Path,
                    default=ROOT / "data" / "samples" / "fnspid_clean_48040_seed42.csv")
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "student")
    args = ap.parse_args()

    print("environment")
    check(sys.version_info >= (3, 11), f"Python 3.11+ (found {sys.version.split()[0]})")
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        check(True, "torch and transformers import")
    except ImportError as exc:
        check(False, f"torch and transformers import ({exc}); see requirements.txt")
        return 1

    print("teacher labels (in the clone)")
    labels_path = ROOT / "data" / "labels" / "teacher_full.jsonl"
    manifest = json.loads((ROOT / "data" / "labels" / "teacher_full.manifest.json").read_text(encoding="utf-8"))
    label_uids: set[str] = set()
    if check(labels_path.exists(), "labels file present"):
        check(sha256_text(labels_path) == manifest["sha256"], "labels sha256 matches the manifest")
        rows = [json.loads(line) for line in labels_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        check(len(rows) == manifest["rows"], f"labels row count {len(rows):,} (expected {manifest['rows']:,})")
        label_uids = {r["uid"] for r in rows if not r["uid"].endswith(DUP_SUFFIX)}

    print("headline text (from the shared Drive folder)")
    if check(args.headlines.exists(), f"headlines CSV present at {args.headlines}"):
        check(sha256(args.headlines) == HEADLINES_SHA256, "headlines sha256 matches")
        with open(args.headlines, encoding="utf-8", newline="") as fh:
            uids = {row["uid"] for row in csv.DictReader(fh)}
        check(len(uids) == HEADLINES_ROWS, f"headlines row count {len(uids):,} (expected {HEADLINES_ROWS:,})")
        if label_uids:
            missing = len(label_uids - uids)
            check(missing == 0, f"every labelled headline has its text ({missing} missing)")

    print("student checkpoint (from the shared Drive folder)")
    if check(args.checkpoint.is_dir(), f"checkpoint directory present at {args.checkpoint}"):
        from distillery_agent import taxonomy
        from distillery_agent.student import StudentClassifier

        try:
            clf = StudentClassifier.load(args.checkpoint, device="cpu")  # verifies sha256 from meta.json
            check(True, f"checkpoint loads, weights match meta.json (run {clf.meta.get('timestamp', '?')})")
        except Exception as exc:  # report, don't crash: the point is a full list of what's wrong
            check(False, f"checkpoint loads ({type(exc).__name__}: {exc})")
        else:
            preds = clf.classify(["Acme Corp Withdraws Full-Year Guidance, Cites Weak Demand",
                                  "Kestrel Mining To Present At Industry Conference"])
            allowed = {"category": taxonomy.CATEGORIES, "materiality": taxonomy.MATERIALITY,
                       "direction": taxonomy.DIRECTION}
            valid = all(p.labels[h] in allowed[h] for p in preds for h in allowed)
            check(valid, "classify() returns labels from the allowed sets")
            for p in preds:
                print("         ", p.labels, {k: round(v, 2) for k, v in p.confidence.items()})

    failed = [what for ok, what in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
