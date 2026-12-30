"""find_similar: the nearest past headlines to a piece of text, with the labels the teacher gave them.

    python -m distillery_agent.similar build      # once, ~2-4 min on a laptop CPU; writes data/index/

The knowledge base is the 43,296 labelled headlines. Each is embedded with
sentence-transformers/all-MiniLM-L6-v2 (mean-pooled, L2-normalised: the model's own recipe), and
similarity is the cosine, computed exactly with one matrix product. At this size an approximate
index (FAISS) would add a dependency and buy nothing measurable.

No look-ahead: pass `before` (the digest's as-of date) and only headlines published strictly
earlier are searched, so "what similar news looked like in the past" never shows the future.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import paths
from .store import NewsStore, StoreError, _as_date

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LENGTH = 128
MAX_K = 50


class IndexError_(Exception):
    pass


class Embedder:
    """all-MiniLM-L6-v2 through plain transformers (no extra package): mean pooling + L2 norm."""

    def __init__(self, name: str = EMBED_MODEL, device: str = "cpu"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(device).eval()
        self.device = device

    def encode(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = self.tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                                     max_length=MAX_LENGTH, return_tensors="pt").to(self.device)
                h = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                out.append(self.torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy())
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 384), np.float32)


def build(store: NewsStore, out_dir: Path = paths.INDEX_DIR, embedder: Embedder | None = None) -> dict:
    headlines = store.all_headlines()  # sorted by uid: a stable order
    embedder = embedder or Embedder()
    vectors = embedder.encode([h.title for h in headlines])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "vectors.npy", vectors)
    uids = [h.uid for h in headlines]
    meta = {"model": EMBED_MODEL, "count": len(uids), "dim": int(vectors.shape[1]),
            "uids_sha256": hashlib.sha256("\n".join(uids).encode()).hexdigest(),
            "store_csv_sha256": store.meta.get("source_csv_sha256"),
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out_dir / "uids.json").write_text(json.dumps(uids), encoding="utf-8")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


class SimilarIndex:
    def __init__(self, store: NewsStore, index_dir: Path = paths.INDEX_DIR, embedder: Embedder | None = None):
        index_dir = Path(index_dir)
        if not (index_dir / "vectors.npy").exists():
            raise IndexError_(f"no similarity index at {index_dir}; run: python -m distillery_agent.similar build")
        self.store = store
        self.meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
        if self.meta.get("store_csv_sha256") != store.meta.get("source_csv_sha256"):
            raise IndexError_("the similarity index was built from a different news store; rebuild it")
        self.uids: list[str] = json.loads((index_dir / "uids.json").read_text(encoding="utf-8"))
        self.vectors = np.load(index_dir / "vectors.npy")
        rows = {h.uid: h for h in store.all_headlines()}
        self.dates = np.array([rows[u].published for u in self.uids])
        self.pos = {u: i for i, u in enumerate(self.uids)}
        self._embedder, self._lock = embedder, threading.Lock()

    @property
    def embedder(self) -> Embedder:
        with self._lock:
            if self._embedder is None:
                try:
                    self._embedder = Embedder(self.meta["model"])
                except (OSError, ImportError) as exc:
                    raise IndexError_("Searching by free text needs the MiniLM model, which could not be "
                                      "loaded (the first use downloads it, so it needs internet). Searching "
                                      f"by a headline id still works. ({type(exc).__name__})") from exc
            return self._embedder

    def find(self, text: str | None = None, uid: str | None = None, k: int = 5,
             before: str | None = None) -> list[dict]:
        """Nearest headlines to `text`, or to the stored headline `uid` (itself excluded).
        `before` (YYYY-MM-DD) restricts results to headlines published strictly earlier."""
        if (text is None) == (uid is None):
            raise StoreError("give exactly one of text or uid")
        if not 1 <= int(k) <= MAX_K:
            raise StoreError(f"k must be between 1 and {MAX_K}")
        if uid is not None:
            if uid not in self.pos:
                raise StoreError(f"headline id not in the store: {uid}")
            q = self.vectors[self.pos[uid]]
        else:
            text = " ".join(str(text).split())
            if not text:
                raise StoreError("text is empty")
            q = self.embedder.encode([text[:1000]])[0]
        scores = self.vectors @ q
        ok = np.ones(len(scores), bool)
        if before is not None:
            ok &= self.dates < _as_date(before, "before").isoformat()
        if uid is not None:
            ok[self.pos[uid]] = False
        candidates = np.flatnonzero(ok)
        if candidates.size == 0:
            return []
        take = candidates[np.argsort(-scores[candidates], kind="stable")[:int(k)]]
        found = self.store.get([self.uids[i] for i in take])
        labels = self.store.teacher_labels([self.uids[i] for i in take])
        return [{**found[self.uids[i]].to_dict(), "similarity": round(float(scores[i]), 4),
                 "labels": labels.get(self.uids[i])} for i in take]


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] != ["build"]:
        print("usage: python -m distillery_agent.similar build")
        return 2
    print(json.dumps(build(NewsStore()), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
