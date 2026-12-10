"""Reading and checking the Retailrocket files."""

import hashlib
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)
EVENT_COLUMNS = ["timestamp", "visitorid", "event", "itemid", "transactionid"]
EVENT_TYPES = ["view", "addtocart", "transaction"]
KEPT_PROPERTIES = ("categoryid", "available")


class DataError(RuntimeError):
    """The data is not what was expected."""


def sha256(path: Path) -> str:
    """Checksum of a file, read in blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_checksums(raw_dir: Path, expected: dict[str, str]) -> None:
    """Raise if a file is missing or differs from the checksum recorded in the config."""
    for name, wanted in expected.items():
        path = raw_dir / name
        if not path.exists():
            raise DataError(f"{path} is missing; download it from Kaggle (see the README)")
        if sha256(path) != wanted:
            raise DataError(f"{name} differs from the file the project was built with")


def read_events(path: Path) -> pd.DataFrame:
    """Events in time order; timestamps are Unix milliseconds, read as UTC (zone not stated)."""
    events = pd.read_csv(
        path,
        dtype={"visitorid": "int64", "itemid": "int64", "event": "category"},
        keep_default_na=True,
    )
    if list(events.columns) != EVENT_COLUMNS:
        raise DataError(f"Unexpected columns in {path.name}: {list(events.columns)}")
    unknown = set(events["event"].cat.categories) - set(EVENT_TYPES)
    if unknown:
        raise DataError(f"Unknown event types: {unknown}")
    events["time"] = pd.to_datetime(events["timestamp"], unit="ms")
    events["event"] = events["event"].astype(str)
    events = events.drop(columns="timestamp").sort_values("time", kind="stable")
    return events.reset_index(drop=True)[["time", "visitorid", "event", "itemid", "transactionid"]]


def read_item_state(paths: list[Path], chunk_rows: int = 2_000_000) -> pd.DataFrame:
    """Only the category and availability rows of the item property files.

    The other properties are hashed text and numbers with no stated meaning, so they are
    not used. The files are read in chunks because together they hold about 20 million rows.
    """
    kept, total = [], 0
    for path in paths:
        for chunk in pd.read_csv(path, chunksize=chunk_rows, dtype={"value": "string"}):
            total += len(chunk)
            kept.append(chunk[chunk["property"].isin(KEPT_PROPERTIES)])
    state = pd.concat(kept, ignore_index=True)
    state["time"] = pd.to_datetime(state["timestamp"], unit="ms")
    state = state.drop(columns="timestamp").sort_values("time", kind="stable")
    logger.info("Read %d property rows, kept %d", total, len(state))
    state.attrs["total_rows"] = total
    return state.reset_index(drop=True)[["time", "itemid", "property", "value"]]


def check_events(events: pd.DataFrame, stated: dict) -> dict:
    """Facts about the events file; raises if the stated counts do not match."""
    counts = events["event"].value_counts()
    found = {
        "events": len(events),
        "views": int(counts.get("view", 0)),
        "addtocart": int(counts.get("addtocart", 0)),
        "transactions": int(counts.get("transaction", 0)),
        "visitors": int(events["visitorid"].nunique()),
    }
    wrong = {k: (found[k], stated[k]) for k in found if found[k] != stated[k]}
    if wrong:
        raise DataError(f"Counts differ from the dataset page (found, stated): {wrong}")
    per_visitor = events.groupby("visitorid").size().sort_values(ascending=False)
    top = max(1, int(len(per_visitor) * 0.001))
    buyers = events.loc[events["event"] == "transaction", "visitorid"].nunique()
    hours = events["time"].dt.floor("h")
    duplicates = events.duplicated(["time", "visitorid", "event", "itemid", "transactionid"])
    items = events["itemid"]
    per_day = events.groupby(events["time"].dt.floor("D")).size()
    return {
        **found,
        "items": int(items.nunique()),
        "first": str(events["time"].iloc[0]),
        "last": str(events["time"].iloc[-1]),
        "exact_duplicate_rows": int(duplicates.sum()),
        "transactions_with_id": int(
            events.loc[events["event"] == "transaction", "transactionid"].notna().sum()
        ),
        "distinct_transaction_ids": int(events["transactionid"].nunique()),
        "ids_on_non_transactions": int(
            events.loc[events["event"] != "transaction", "transactionid"].notna().sum()
        ),
        "buyers": int(buyers),
        "visitors_with_one_event": int((per_visitor == 1).sum()),
        "events_per_visitor_quantiles": {
            str(q): float(per_visitor.quantile(q)) for q in (0.5, 0.9, 0.99, 0.999)
        },
        "max_events_one_visitor": int(per_visitor.iloc[0]),
        "top_0_1_percent_visitors": top,
        "top_0_1_percent_share_of_events": round(
            float(per_visitor.iloc[:top].sum() / len(events)), 4
        ),
        "visitors_over_1000_events": int((per_visitor > 1000).sum()),
        "events_per_day_min_median_max": [
            int(v) for v in per_day.describe()[["min", "50%", "max"]]
        ],
        "hours_with_no_events": int(
            pd.date_range(hours.min(), hours.max(), freq="h").difference(hours.unique()).size
        ),
    }
