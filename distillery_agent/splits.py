"""The exact train / validation / test split the student was trained and scored on.

Reproduced from the pipeline (Ron074/distillery-news, code/train_student.py: load_dataset,
drop_near_duplicates, split_by_time) so that every number the agent reports is measured on the same
rows as the pipeline's. `check_matches_checkpoint` refuses to go on if the counts differ from the
ones recorded in the checkpoint's meta.json.

Used only by the evaluation scripts. The running agent never needs it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import paths

DUP_SUFFIX = "_dup"  # teacher self-consistency repeats; not extra data
FIELDS = ("category", "materiality", "direction")


def load_labelled(labels_file: Path = paths.LABELS, csv_file: Path = paths.HEADLINES_CSV) -> pd.DataFrame:
    """Teacher labels joined to headline text, one row per headline, in labels-file order."""
    rows = [json.loads(line) for line in Path(labels_file).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    df = pd.DataFrame(rows)
    df = df[~df["uid"].str.endswith(DUP_SUFFIX)]
    meta = pd.read_csv(csv_file, dtype=str)[["uid", "Date", "Article_title", "Stock_symbol"]]
    df = df.merge(meta, on="uid", how="inner")
    df["year"] = pd.to_datetime(df["Date"], errors="coerce", utc=True).dt.year
    df = df.dropna(subset=["year", "Article_title"])
    df["year"] = df["year"].astype(int)
    return df


def drop_near_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Same key as the pipeline: lower-case, digits to '#', keep only letters, '#' and spaces."""
    key = (df["Article_title"].str.lower()
           .str.replace(r"[0-9]+", "#", regex=True)
           .str.replace(r"[^a-z# ]", "", regex=True)
           .str.replace(r"\s+", " ", regex=True).str.strip())
    before = len(df)
    df = df.loc[~key.duplicated()].copy()
    return df, before - len(df)


def split_by_time(df: pd.DataFrame, val_year: int = 2018, test_from: int = 2019):
    return df[df["year"] < val_year], df[df["year"] == val_year], df[df["year"] >= test_from]


def load_splits(meta: dict | None = None):
    """(train, val, test) exactly as the checkpoint was trained, checked against its meta.json."""
    df = load_labelled()
    df, dropped = drop_near_duplicates(df)
    split = (meta or {}).get("split", {})
    train, val, test = split_by_time(df, split.get("val_year", 2018), split.get("test_from", 2019))
    if meta:
        check_matches_checkpoint(meta, len(train), len(val), len(test), dropped)
    return train, val, test


def check_matches_checkpoint(meta: dict, n_train: int, n_val: int, n_test: int, dropped: int) -> None:
    want = (meta.get("n_train"), meta.get("n_val"), meta.get("n_test"), meta.get("near_duplicates_dropped"))
    got = (n_train, n_val, n_test, dropped)
    if want != got:
        raise SystemExit(f"split does not match the checkpoint's meta.json: want {want}, got {got}")
