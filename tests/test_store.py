import pytest

from distillery_agent.store import NewsStore, StoreError, normalise_ticker, parse_row, parse_timestamp


def test_build_loads_good_rows_and_counts_each_rejection(data):
    r = data["report"]
    assert r["headlines"] == 6
    assert r["rejected"] == {"bad uid": 1, "bad date": 1, "empty or overlong title": 1, "bad ticker": 1,
                             "duplicate uid": 1}
    assert r["teacher_labels"] == 5          # the _dup repeat is not loaded as a second answer
    assert (r["first_date"], r["last_date"]) == ("2018-06-01", "2019-03-01")


def test_parser_normalises_ticker_and_date():
    h, err = parse_row({"uid": "h00000000000000aa", "Date": "2019-01-05 13:30:00 UTC",
                        "Article_title": "  Some   title ", "Stock_symbol": " brk.b "})
    assert err is None
    assert (h.ticker, h.published, h.published_at, h.title) == ("BRK.B", "2019-01-05", "2019-01-05T13:30:00Z",
                                                                "Some title")
    assert normalise_ticker("") is None and normalise_ticker("TOO-LONG-TICKER") is None
    assert parse_timestamp("2019-01-05T10:00:00+02:00").hour == 8   # converted to UTC
    assert parse_timestamp("not a date") is None


def test_fetch_filters_by_ticker_and_inclusive_dates_newest_first(news):
    got = news.fetch(["acme"], "2019-01-02", "2019-02-11")
    assert [h.uid for h in got] == ["h0000000000000006", "h0000000000000002", "h0000000000000001"]
    assert news.fetch(["ACME", "BETA"], "2019-01-01", "2019-12-31", limit=2)[0].uid == "h0000000000000004"


@pytest.mark.parametrize("tickers,start,end,msg", [
    ([], "2019-01-01", "2019-02-01", "no tickers"),
    (["ZZZZ"], "2019-01-01", "2019-02-01", "not in the news corpus"),
    (["AC ME"], "2019-01-01", "2019-02-01", "not a valid ticker"),
    (["ACME"], "2019-02-01", "2019-01-01", "after end"),
    (["ACME"], "2019/01/01", "2019-02-01", "YYYY-MM-DD"),
    (["ACME"], "2025-01-01", "2025-02-01", "outside the corpus"),
])
def test_fetch_rejects_bad_input_with_a_reason(news, tickers, start, end, msg):
    with pytest.raises(StoreError, match=msg):
        news.fetch(tickers, start, end)


def test_empty_range_inside_corpus_is_not_an_error(news):
    assert news.fetch(["BETA"], "2018-07-01", "2018-08-01") == []


def test_teacher_labels_and_coverage(news):
    assert news.teacher_labels(["h0000000000000003", "nope"]) == {
        "h0000000000000003": {"category": "merger", "materiality": "high", "direction": "bull"}}
    cov = {c["ticker"]: c for c in news.ticker_coverage(["ACME", "ZZZZ"])}
    assert cov["ACME"]["headlines"] == 4 and not cov["ZZZZ"]["known"]


def test_missing_store_gives_an_instruction(tmp_path):
    with pytest.raises(StoreError, match="store build"):
        NewsStore(tmp_path / "nope.sqlite")
