"""classify_headlines: the student's three labels per headline, with calibrated confidence.

Loads the 419 MB checkpoint once, lazily, on first use. Raw logits are cached in memory.sqlite per
(headline, checkpoint), so a headline is never run through the model twice; the calibration
temperatures are applied when reading, so refitting calibration never invalidates the cache.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from . import calibration, paths
from .memory import Memory
from .store import NewsStore, StoreError
from .types import FIELDS, Classification


class ModelUnavailable(Exception):
    """The student model could not be loaded. The message says what to do about it."""


def _load_failure_message(checkpoint: Path, exc: Exception) -> str:
    if isinstance(exc, FileNotFoundError):
        return (f"The student model is missing at {checkpoint}. Copy the contents of the "
                "agent_finbert_3head_2026-11-12 folder from the shared Drive into checkpoints/student/ "
                "(README: 'Getting the data and the weights').")
    if isinstance(exc, calibration.CalibrationError):
        return f"The model's calibration file is not usable: {exc}"
    if isinstance(exc, ValueError):
        return f"The student model at {checkpoint} failed its integrity check: {exc}"
    if isinstance(exc, ImportError):
        return "PyTorch or transformers is not installed; install requirements.txt."
    if isinstance(exc, OSError):
        return ("The model's configuration could not be loaded. The first run downloads a few KB from "
                f"Hugging Face, so it needs internet ({type(exc).__name__}).")
    return f"The student model could not be loaded ({type(exc).__name__}: {exc})."


class Classifier:
    def __init__(self, store: NewsStore, memory: Memory, checkpoint: Path = paths.CHECKPOINT,
                 calibration_path: Path = paths.CALIBRATION, device: str = "cpu"):
        self.store, self.memory = store, memory
        self.checkpoint, self.calibration_path, self.device = Path(checkpoint), calibration_path, device
        self._student = None
        self._lock = threading.Lock()
        self.calibration: dict | None = None

    # The model is loaded on first use, not at import, so the front end starts instantly and a
    # teammate without the checkpoint can still use everything that does not need it.
    @property
    def student(self):
        with self._lock:
            if self._student is None:
                try:
                    from .student import StudentClassifier  # imports torch

                    student = StudentClassifier.load(self.checkpoint, device=self.device)
                    self.calibration = calibration.load(student.meta.get("sha256"), self.calibration_path)
                except Exception as exc:  # nothing is cached, so the next call tries again
                    raise ModelUnavailable(_load_failure_message(self.checkpoint, exc)) from exc
                self._student = student
            return self._student

    @property
    def files_present(self) -> bool:
        """Cheap check, without loading: are the checkpoint files there?"""
        return (self.checkpoint / "student.pt").exists() and (self.checkpoint / "heads.json").exists()

    @property
    def checkpoint_id(self) -> str:
        return self.student.meta.get("sha256") or "unversioned"

    @property
    def temperatures(self) -> dict[str, float]:
        _ = self.student
        return self.calibration["temperatures"]

    @property
    def cutoff(self) -> float:
        _ = self.student
        return float(self.calibration["routing"]["cutoff"])

    def label_names(self, field: str) -> list[str]:
        return self.student.heads[field]

    def classify_texts(self, texts: list[str]) -> list[Classification]:
        """For text that is not in the store (e.g. a headline pasted into chat). Not cached."""
        preds = self.student.classify(texts, temperatures=self.temperatures)
        return [Classification(uid="", labels=p.labels, confidence=p.confidence) for p in preds]

    def classify(self, uids: list[str]) -> list[Classification]:
        """Labels for headlines in the store, in the order asked. Unknown uids raise StoreError."""
        uids = list(dict.fromkeys(uids))
        if not uids:
            return []
        found = self.store.get(uids)
        missing = [u for u in uids if u not in found]
        if missing:
            raise StoreError(f"{len(missing)} headline id(s) not in the store, e.g. {missing[0]}")
        cached = self.memory.student_cache_get(uids, self.checkpoint_id)
        todo = [u for u in uids if u not in cached]
        if todo:
            z = self.student.logits([found[u].title for u in todo])
            fresh = {u: {f: z[f][i].tolist() for f in FIELDS} for i, u in enumerate(todo)}
            self.memory.student_cache_put(fresh, self.checkpoint_id)
            cached.update(fresh)
        return [self._from_logits(u, cached[u]) for u in uids]

    def _from_logits(self, uid: str, z: dict) -> Classification:
        labels, conf = {}, {}
        for f in FIELDS:
            p = calibration.softmax(np.asarray([z[f]], dtype=np.float64) / self.temperatures[f])[0]
            k = int(p.argmax())
            labels[f], conf[f] = self.label_names(f)[k], float(p[k])
        return Classification(uid=uid, labels=labels, confidence=conf)
