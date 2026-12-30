"""Calibrate the student's confidence, and choose the routing cutoff from it.

    python -m distillery_agent.calibration fit        # needs data/eval/logits_val.npz (scripts/compute_logits.py)

Routing sends a headline to the LLM when its least confident field is below a cutoff, so that
confidence has to mean something. The raw student is over-confident. One temperature per field,
fitted by minimising negative log-likelihood against the teacher's labels on the 2018 validation
year, rescales confidence without changing any label (dividing logits by a positive number never
moves the argmax). Same method as the pipeline's M6, refitted here on this code's own logits.

A per-class bias would raise accuracy further, but it moves the operating point toward the common
classes and roughly halves recall on `high` materiality, the class this agent exists to find. It is
measured in the evaluation, not used for routing.

The cutoff is the quantile of validation-year confidence that escalates a chosen share (default 20%).
Nothing here looks at the 2019+ test split; the evaluation applies the cutoff to it unchanged.

Writes distillery_agent/calibration.json (small, committed), tied to one checkpoint by its sha256.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import paths
from .types import FIELDS

DEFAULT_ESCALATE_SHARE = 0.20


class CalibrationError(Exception):
    pass


# ---- maths (numpy/scipy only; no torch, so it runs anywhere) ------------------------------------

def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def softmax(z: np.ndarray) -> np.ndarray:
    return np.exp(log_softmax(z))


def nll(z: np.ndarray, y: np.ndarray) -> float:
    return float(-log_softmax(z)[np.arange(len(y)), y].mean())


def fit_temperature(z: np.ndarray, y: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar

    r = minimize_scalar(lambda lt: nll(z / np.exp(lt), y), bounds=(-3, 3), method="bounded")
    return float(np.exp(r.x))


def fit_temperature_bias(z: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    from scipy.optimize import minimize

    def f(p):
        b = np.concatenate([[0.0], p[1:]])
        return nll(z / np.exp(p[0]) + b, y)

    r = minimize(f, np.zeros(z.shape[1]), method="L-BFGS-B")
    return float(np.exp(r.x[0])), np.concatenate([[0.0], r.x[1:]])


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: average |confidence - accuracy| over 10 equal-width bins."""
    conf, correct = p.max(1), p.argmax(1) == y
    idx = np.clip((conf * bins).astype(int), 0, bins - 1)
    return float(sum((idx == b).mean() * abs(conf[idx == b].mean() - correct[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))


def min_confidence(z: dict[str, np.ndarray], temperatures: dict[str, float]) -> np.ndarray:
    return np.min(np.stack([softmax(z[f] / temperatures[f]).max(1) for f in FIELDS], 1), 1)


def load_logits(split: str) -> dict:
    path = paths.EVAL_CACHE / f"logits_{split}.npz"
    if not path.exists():
        raise CalibrationError(f"{path} missing; run scripts/compute_logits.py first")
    f = np.load(path, allow_pickle=False)
    return {k: f[k] for k in f.files}


# ---- the committed file ---------------------------------------------------------------------

def fit(escalate_share: float = DEFAULT_ESCALATE_SHARE, out: Path = paths.CALIBRATION) -> dict:
    if not 0.0 <= escalate_share < 1.0:
        raise CalibrationError("escalate_share must be in [0, 1)")
    v = load_logits("val")
    temps = {f: fit_temperature(v[f"z_{f}"], v[f"y_{f}"]) for f in FIELDS}
    conf = min_confidence({f: v[f"z_{f}"] for f in FIELDS}, temps)
    cutoff = float(np.quantile(conf, escalate_share)) if escalate_share > 0 else 0.0
    cal = {
        "checkpoint_sha256": str(v["checkpoint_sha256"]),
        "temperatures": temps,
        "routing": {"cutoff": cutoff, "escalate_share_on_fit_split": escalate_share,
                    "rule": "escalate when min over fields of calibrated top probability < cutoff"},
        "fitted_on": f"2018 validation year, {len(v['uid'])} headlines, NLL against teacher labels",
        "fitted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    Path(out).write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")
    return cal


def load(checkpoint_sha256: str | None = None, path: Path = paths.CALIBRATION) -> dict:
    """The committed calibration. Refuses one fitted for different weights: temperatures fitted on
    one checkpoint mean nothing for another."""
    path = Path(path)
    if not path.exists():
        raise CalibrationError(f"{path} missing; run: python -m distillery_agent.calibration fit")
    cal = json.loads(path.read_text(encoding="utf-8"))
    if checkpoint_sha256 and cal.get("checkpoint_sha256") != checkpoint_sha256:
        raise CalibrationError("calibration.json was fitted for a different student checkpoint; refit it")
    if set(cal.get("temperatures", {})) != set(FIELDS) or any(t <= 0 for t in cal["temperatures"].values()):
        raise CalibrationError("calibration.json has missing or non-positive temperatures")
    return cal


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] != "fit":
        print("usage: python -m distillery_agent.calibration fit [escalate_share, default 0.20]")
        return 2
    share = float(argv[1]) if len(argv) > 1 else DEFAULT_ESCALATE_SHARE
    print(json.dumps(fit(share), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
