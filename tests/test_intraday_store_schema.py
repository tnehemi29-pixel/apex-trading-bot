"""append_dedup must survive table schema evolution. Phase 7 added columns to
the entry TradeLedger, ClosedTrades and portfolio-state tables; appending a
wider row under an older, narrower CSV header used to write ragged rows."""

import pandas as pd

from apex.intraday.store import append_dedup


def test_new_columns_are_added_without_corrupting_existing_rows(tmp_path):
    path = tmp_path / "t.csv"
    append_dedup(path, [{"id": "a", "value": 1.0}], ["id"])
    n = append_dedup(path, [{"id": "b", "value": 2.0, "extra": "x"}], ["id"])
    df = pd.read_csv(path)
    assert n == 1 and list(df.columns) == ["id", "value", "extra"]
    assert df["id"].tolist() == ["a", "b"] and df["value"].tolist() == [1.0, 2.0]
    assert pd.isna(df.loc[0, "extra"]) and df.loc[1, "extra"] == "x"  # old row keeps an empty cell, not an invented value


def test_dedup_still_applies_after_a_schema_change(tmp_path):
    path = tmp_path / "t.csv"
    append_dedup(path, [{"id": "a", "value": 1.0}], ["id"])
    append_dedup(path, [{"id": "b", "value": 2.0, "extra": "x"}], ["id"])
    assert append_dedup(path, [{"id": "a", "value": 9.0, "extra": "y"}], ["id"]) == 0
    assert len(pd.read_csv(path)) == 2


def test_narrower_or_reordered_rows_line_up_with_the_existing_header(tmp_path):
    path = tmp_path / "t.csv"
    append_dedup(path, [{"id": "a", "value": 1.0, "extra": "x"}], ["id"])
    append_dedup(path, [{"extra": "y", "id": "b"}], ["id"])  # reordered and missing `value`
    df = pd.read_csv(path)
    assert list(df.columns) == ["id", "value", "extra"] and df["extra"].tolist() == ["x", "y"] and pd.isna(df.loc[1, "value"])


def test_unchanged_schema_behaves_exactly_as_before(tmp_path):
    path = tmp_path / "t.csv"
    assert append_dedup(path, [{"id": "a", "value": 1.0}], ["id"]) == 1
    assert append_dedup(path, [{"id": "b", "value": 2.0}], ["id"]) == 1
    assert path.read_text().splitlines() == ["id,value", "a,1.0", "b,2.0"]
