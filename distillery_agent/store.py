"""The news store: FNSPID headlines in SQLite, indexed by ticker and date, plus the parser that loads them.

    python -m distillery_agent.store build        # once, ~5 s; writes data/news.sqlite

The CSV from the shared Drive folder is parsed row by row. A row is rejected, with a counted reason,
if its uid, ticker, date or title is malformed, or if its uid was already seen. Tickers are
normalised to upper case and dates to UTC. The teacher's labels are loaded beside the headlines:
they are the answers claude-opus-5 already gave, so escalate_to_llm can reuse them instead of paying
again.

fetch_headlines reads only this database. The agent never reads or stores price data.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path

from . import paths, taxonomy
from .types import FIELDS, Headline

UID_RE = re.compile(r"h[0-9a-f]{16}")
TICKER_RE = re.compile(r"[A-Z][A-Z0-9.\-]{0,9}")
MAX_TITLE_CHARS = 500
DUP_SUFFIX = "_dup"
ALLOWED = {"category": taxonomy.CATEGORIES, "materiality": taxonomy.MATERIALITY,
           "direction": taxonomy.DIRECTION}

SCHEMA = """
CREATE TABLE IF NOT EXISTS headlines (
    uid          TEXT PRIMARY KEY,
    ticker       TEXT NOT NULL,
    published    TEXT NOT NULL,      -- YYYY-MM-DD, UTC
    published_at TEXT NOT NULL,      -- ISO 8601, UTC
    title        TEXT NOT NULL,
    url          TEXT NOT NULL DEFAULT '',
    publisher    TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_headlines_ticker_date ON headlines (ticker, published);
CREATE INDEX IF NOT EXISTS idx_headlines_date ON headlines (published);
CREATE TABLE IF NOT EXISTS teacher_labels (
    uid         TEXT PRIMARY KEY REFERENCES headlines (uid),
    category    TEXT NOT NULL,
    materiality TEXT NOT NULL,
    direction   TEXT NOT NULL,
    model       TEXT NOT NULL,
    effort      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS store_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class StoreError(Exception):
    """Raised for a request the store cannot answer: bad arguments, or no database built yet."""


# ------------------------------------------------------------------------------------- parsing

def normalise_ticker(raw: str) -> str | None:
    t = (raw or "").strip().upper()
    return t if TICKER_RE.fullmatch(t) else None


def parse_timestamp(raw: str) -> datetime | None:
    """FNSPID writes 'YYYY-MM-DD HH:MM:SS UTC'. Also accepts ISO 8601 and a bare date, all as UTC."""
    s = (raw or "").strip()
    if s.endswith(" UTC"):
        s = s[:-4]
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def clean_title(raw: str) -> str | None:
    t = re.sub(r"\s+", " ", (raw or "")).strip()
    return t if t and len(t) <= MAX_TITLE_CHARS else None


def parse_row(row: dict) -> tuple[Headline | None, str | None]:
    """One CSV row to a Headline, or (None, reason). Never raises on bad data."""
    uid = (row.get("uid") or "").strip()
    if not UID_RE.fullmatch(uid):
        return None, "bad uid"
    ticker = normalise_ticker(row.get("Stock_symbol", ""))
    if ticker is None:
        return None, "bad ticker"
    ts = parse_timestamp(row.get("Date", ""))
    if ts is None:
        return None, "bad date"
    title = clean_title(row.get("Article_title", ""))
    if title is None:
        return None, "empty or overlong title"
    return Headline(uid=uid, ticker=ticker, published=ts.date().isoformat(),
                    published_at=ts.isoformat().replace("+00:00", "Z"), title=title,
                    url=(row.get("Url") or "").strip(), publisher=(row.get("Publisher") or "").strip()), None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build(db_path: Path = paths.NEWS_DB, csv_path: Path = paths.HEADLINES_CSV,
          labels_path: Path = paths.LABELS) -> dict:
    """(Re)build the store from scratch. Returns a report of what was loaded and rejected."""
    if not Path(csv_path).exists():
        raise StoreError(f"headlines CSV not found at {csv_path}; see README 'Getting the data'")
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_suffix(".building")
    tmp.unlink(missing_ok=True)

    rejected: Counter[str] = Counter()
    seen: set[str] = set()
    rows: list[Headline] = []
    with open(csv_path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            h, reason = parse_row(row)
            if h is None:
                rejected[reason] += 1
                continue
            if h.uid in seen:
                rejected["duplicate uid"] += 1
                continue
            seen.add(h.uid)
            rows.append(h)

    labels, label_rejected = [], Counter()
    if Path(labels_path).exists():
        for line in Path(labels_path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["uid"].endswith(DUP_SUFFIX):
                continue  # the self-consistency repeats are not a second answer to keep
            if r["uid"] not in seen:
                label_rejected["no matching headline"] += 1
                continue
            if any(r.get(f) not in ALLOWED[f] for f in FIELDS):
                label_rejected["label outside the taxonomy"] += 1
                continue
            labels.append((r["uid"], r["category"], r["materiality"], r["direction"],
                           r.get("model", ""), r.get("effort", "")))

    with closing(sqlite3.connect(tmp)) as con, con:
        con.executescript(SCHEMA)
        con.executemany("INSERT INTO headlines VALUES (?,?,?,?,?,?,?)",
                        [(h.uid, h.ticker, h.published, h.published_at, h.title, h.url, h.publisher)
                         for h in rows])
        con.executemany("INSERT INTO teacher_labels VALUES (?,?,?,?,?,?)", labels)
        first, last = con.execute("SELECT MIN(published), MAX(published) FROM headlines").fetchone()
        report = {
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_csv": Path(csv_path).name, "source_csv_sha256": _sha256(Path(csv_path)),
            "headlines": len(rows), "rejected": dict(rejected),
            "teacher_labels": len(labels), "labels_rejected": dict(label_rejected),
            "tickers": con.execute("SELECT COUNT(DISTINCT ticker) FROM headlines").fetchone()[0],
            "first_date": first, "last_date": last,
        }
        con.executemany("INSERT INTO store_meta VALUES (?,?)",
                        [(k, json.dumps(v)) for k, v in report.items()])
    tmp.replace(db_path)  # atomic: a half-built store never replaces a good one
    return report


# ------------------------------------------------------------------------------------- reading

def _row_to_headline(r) -> Headline:
    return Headline(uid=r[0], ticker=r[1], published=r[2], published_at=r[3], title=r[4],
                    url=r[5], publisher=r[6])


_COLS = "uid, ticker, published, published_at, title, url, publisher"


class NewsStore:
    """Read-only access to the built store. Safe to share across Streamlit reruns (one connection
    per call; SQLite handles concurrent readers)."""

    def __init__(self, db_path: Path = paths.NEWS_DB):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise StoreError(f"no news store at {self.db_path}; run: python -m distillery_agent.store build")
        meta = dict(self._query("SELECT key, value FROM store_meta"))
        self.meta = {k: json.loads(v) for k, v in meta.items()}
        self.first_date = date.fromisoformat(self.meta["first_date"])
        self.last_date = date.fromisoformat(self.meta["last_date"])
        self._tickers: frozenset[str] | None = None

    def _query(self, sql: str, params: tuple | list = ()):
        # as_uri() gives a proper file:/// URI on every OS (file:///C:/Users/... on Windows) and
        # percent-encodes spaces, '#' and '%', which a hand-built "file:{path}" string does not.
        with closing(sqlite3.connect(self.db_path.resolve().as_uri() + "?mode=ro", uri=True)) as con:
            return con.execute(sql, params).fetchall()

    @property
    def tickers(self) -> frozenset[str]:
        if self._tickers is None:
            self._tickers = frozenset(r[0] for r in self._query("SELECT DISTINCT ticker FROM headlines"))
        return self._tickers

    def unknown_tickers(self, tickers: list[str]) -> list[str]:
        return [t for t in tickers if normalise_ticker(t) not in self.tickers]

    def fetch(self, tickers: list[str], start: str | date, end: str | date,
              limit: int | None = None) -> list[Headline]:
        """Headlines for `tickers` published from `start` to `end` inclusive, newest first.

        Raises StoreError for an empty or malformed ticker list, a ticker the corpus has never
        seen, an unreadable date, start after end, or a range wholly outside the corpus. These are
        the agent's input checks for this tool; failing loudly lets the orchestrator tell the user
        what was wrong instead of returning an empty digest that looks like 'no news'."""
        norm = []
        for t in tickers or []:
            n = normalise_ticker(t)
            if n is None:
                raise StoreError(f"not a valid ticker symbol: {t!r}")
            if n not in norm:
                norm.append(n)
        if not norm:
            raise StoreError("no tickers given")
        unknown = [t for t in norm if t not in self.tickers]
        if unknown:
            raise StoreError(f"not in the news corpus: {', '.join(unknown)}")
        s, e = _as_date(start, "start"), _as_date(end, "end")
        if s > e:
            raise StoreError(f"start {s} is after end {e}")
        if e < self.first_date or s > self.last_date:
            raise StoreError(f"{s} to {e} is outside the corpus ({self.first_date} to {self.last_date})")
        if limit is not None and limit < 1:
            raise StoreError("limit must be at least 1")
        sql = (f"SELECT {_COLS} FROM headlines WHERE ticker IN ({','.join('?' * len(norm))}) "
               "AND published BETWEEN ? AND ? ORDER BY published_at DESC, uid")
        params = [*norm, s.isoformat(), e.isoformat()]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))
        return [_row_to_headline(r) for r in self._query(sql, params)]

    def count(self, tickers: list[str], start: str | date, end: str | date) -> int:
        norm = [normalise_ticker(t) for t in tickers]
        sql = (f"SELECT COUNT(*) FROM headlines WHERE ticker IN ({','.join('?' * len(norm))}) "
               "AND published BETWEEN ? AND ?")
        return self._query(sql, [*norm, _as_date(start, "start").isoformat(),
                                 _as_date(end, "end").isoformat()])[0][0]

    def get(self, uids: list[str]) -> dict[str, Headline]:
        """Headlines by uid; uids not in the store are simply absent from the result."""
        out: dict[str, Headline] = {}
        uids = list(dict.fromkeys(uids))
        for i in range(0, len(uids), 900):  # SQLite caps bound parameters per statement
            chunk = uids[i:i + 900]
            for r in self._query(f"SELECT {_COLS} FROM headlines WHERE uid IN ({','.join('?' * len(chunk))})",
                                 chunk):
                out[r[0]] = _row_to_headline(r)
        return out

    def teacher_labels(self, uids: list[str]) -> dict[str, dict[str, str]]:
        out: dict[str, dict[str, str]] = {}
        uids = list(dict.fromkeys(uids))
        for i in range(0, len(uids), 900):
            chunk = uids[i:i + 900]
            for r in self._query("SELECT uid, category, materiality, direction FROM teacher_labels "
                                 f"WHERE uid IN ({','.join('?' * len(chunk))})", chunk):
                out[r[0]] = {"category": r[1], "materiality": r[2], "direction": r[3]}
        return out

    def ticker_coverage(self, tickers: list[str]) -> list[dict]:
        """How much news each ticker has: count, first and last date (0 and None if unknown).
        The sample is sparse (most tickers have only a few headlines), so the watchlist editor
        should show this before the user picks a date range."""
        out = []
        for t in tickers:
            n = normalise_ticker(t)
            row = self._query("SELECT COUNT(*), MIN(published), MAX(published) FROM headlines WHERE ticker = ?",
                              (n,))[0] if n else (0, None, None)
            out.append({"ticker": n or t, "known": bool(row[0]), "headlines": row[0],
                        "first": row[1], "last": row[2]})
        return out

    def busiest_tickers(self, n: int = 20, start: str | None = None, end: str | None = None) -> list[dict]:
        """Tickers with the most headlines (optionally within a date range): good demo watchlists."""
        s = _as_date(start, "start").isoformat() if start else self.first_date.isoformat()
        e = _as_date(end, "end").isoformat() if end else self.last_date.isoformat()
        rows = self._query("SELECT ticker, COUNT(*) c FROM headlines WHERE published BETWEEN ? AND ? "
                           "GROUP BY ticker ORDER BY c DESC, ticker LIMIT ?", (s, e, int(n)))
        return [{"ticker": t, "headlines": c} for t, c in rows]

    def all_headlines(self) -> list[Headline]:
        return [_row_to_headline(r) for r in self._query(f"SELECT {_COLS} FROM headlines ORDER BY uid")]


def _as_date(value: str | date, name: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value).strip())
    except ValueError:
        raise StoreError(f"{name} date must be YYYY-MM-DD, got {value!r}") from None


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] != ["build"]:
        print("usage: python -m distillery_agent.store build")
        return 2
    report = build()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
