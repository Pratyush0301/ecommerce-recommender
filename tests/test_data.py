import pandas as pd
import pytest

from recsys.config import load_config
from recsys.data import DataError, check_events, read_events, sha256, verify_checksums

HEADER = "timestamp,visitorid,event,itemid,transactionid\n"


def write_events(tmp_path, rows):
    path = tmp_path / "events.csv"
    path.write_text(HEADER + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_events_are_sorted_and_timestamps_read_as_milliseconds(tmp_path):
    path = write_events(
        tmp_path,
        ["1433221332117,5,view,10,", "1433221332000,6,transaction,11,99"],
    )
    events = read_events(path)
    assert events["time"].is_monotonic_increasing
    assert events["time"].iloc[0] == pd.Timestamp("2015-06-02 05:02:12")
    assert events["transactionid"].isna().sum() == 1


def test_unknown_event_type_is_rejected(tmp_path):
    with pytest.raises(DataError, match="Unknown event"):
        read_events(write_events(tmp_path, ["1433221332117,5,click,10,"]))


def test_wrong_columns_are_rejected(tmp_path):
    path = tmp_path / "events.csv"
    path.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    with pytest.raises(DataError, match="columns"):
        read_events(path)


def test_counts_must_match_the_page(tmp_path):
    events = read_events(
        write_events(tmp_path, ["1433221332117,5,view,10,", "1433221332118,5,addtocart,10,"])
    )
    stated = {"events": 2, "views": 1, "addtocart": 1, "transactions": 0, "visitors": 1}
    assert check_events(events, stated)["visitors"] == 1
    with pytest.raises(DataError, match="differ"):
        check_events(events, {**stated, "views": 2})


def test_checksum_mismatch_and_missing_file_are_reported(tmp_path):
    (tmp_path / "a.csv").write_text("x", encoding="utf-8")
    verify_checksums(tmp_path, {"a.csv": sha256(tmp_path / "a.csv")})
    with pytest.raises(DataError, match="differs"):
        verify_checksums(tmp_path, {"a.csv": "0" * 64})
    with pytest.raises(DataError, match="missing"):
        verify_checksums(tmp_path, {"b.csv": "0" * 64})


def test_config_loads_and_has_checksums_for_every_file():
    config = load_config()
    assert config.seed == 42
    assert len(config.data["sha256"]) == 4
