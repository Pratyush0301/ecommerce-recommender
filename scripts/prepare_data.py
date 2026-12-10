"""Verify the downloaded files, check them, and write cleaned copies for later steps."""

import json
import logging

import pandas as pd

from recsys.config import load_config
from recsys.data import check_events, read_events, read_item_state, verify_checksums
from recsys.logging_utils import setup_logging

logger = logging.getLogger("prepare_data")


def main() -> None:
    """Write events, item state and category tree as parquet, plus reports/data_checks.json."""
    config = load_config()
    setup_logging(config.paths["logs_dir"])
    raw, out = config.paths["raw_dir"], config.paths["processed_dir"]
    data = config.data
    verify_checksums(raw, data["sha256"])
    logger.info("Checksums match")

    events = read_events(raw / data["events_file"])
    checks = check_events(events, data["stated"])

    key = ["time", "visitorid", "event", "itemid", "transactionid"]
    events = events.drop_duplicates(key).reset_index(drop=True)
    checks["rows_after_removing_duplicates"] = len(events)

    state = read_item_state([raw / name for name in data["property_files"]])
    total_rows = state.attrs["total_rows"]
    checks["property_rows"] = total_rows
    checks["property_rows_match_page"] = total_rows == data["stated"]["property_rows"]
    checks["items_with_category"] = int(
        state.loc[state["property"] == "categoryid", "itemid"].nunique()
    )
    checks["items_with_availability"] = int(
        state.loc[state["property"] == "available", "itemid"].nunique()
    )
    event_items = set(events["itemid"].unique())
    checks["event_items_with_category"] = len(
        event_items & set(state.loc[state["property"] == "categoryid", "itemid"])
    )

    tree = pd.read_csv(raw / data["category_file"])
    checks["category_rows"] = len(tree)
    checks["category_roots"] = int(tree["parentid"].isna().sum())

    out.mkdir(parents=True, exist_ok=True)
    events.to_parquet(out / "events.parquet")
    state.to_parquet(out / "item_state.parquet")
    tree.to_parquet(out / "category_tree.parquet")
    reports = config.paths["reports_dir"]
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "data_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    logger.info("%s", json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
