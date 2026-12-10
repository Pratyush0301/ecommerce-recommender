import pandas as pd

from recsys.config import load_config
from recsys.retrieval import (
    covisit_candidates,
    item_properties,
    popularity,
    user_item_table,
)

CUTOFF = pd.Timestamp("2015-07-01")
WEIGHTS = {"view": 1.0, "addtocart": 3.0, "transaction": 5.0}


def make(rows):
    frame = pd.DataFrame(rows, columns=["time", "visitorid", "event", "itemid"])
    frame["time"] = pd.to_datetime(frame["time"])
    return frame


def test_popularity_counts_only_the_recent_window_with_event_weights():
    base = make([
        ("2015-06-20", 1, "view", 1),  # older than 7 days
        ("2015-06-28", 2, "view", 2),
        ("2015-06-29", 3, "addtocart", 2),
        ("2015-06-30", 4, "view", 3),
    ])  # fmt: skip
    scores = popularity(base, CUTOFF, 7, WEIGHTS)
    assert scores.to_dict() == {2: 4.0, 3: 1.0}
    assert list(scores.index) == [2, 3]


def test_user_item_table_gives_counts_recency_and_rank():
    history = make([
        ("2015-06-29 12:00", 1, "view", 10),
        ("2015-06-30 00:00", 1, "view", 10),
        ("2015-06-30 12:00", 1, "addtocart", 11),
    ])
    table = user_item_table(history, pd.Index([1]), CUTOFF).set_index("itemid")
    assert table.loc[10, "n_view"] == 2 and table.loc[11, "n_atc"] == 1
    assert table.loc[11, "hours_since_last"] == 12.0
    assert table.loc[11, "recent_rank"] == 0 and table.loc[10, "recent_rank"] == 1


def test_item_properties_use_the_latest_value_before_the_cutoff():
    state = pd.DataFrame({
        "time": pd.to_datetime(["2015-06-01", "2015-06-20", "2015-07-05", "2015-06-01"]),
        "itemid": [1, 1, 1, 2],
        "property": ["categoryid", "categoryid", "categoryid", "available"],
        "value": ["5", "6", "7", "1"],
    })  # fmt: skip
    props = item_properties(state, CUTOFF)
    assert props.loc[1, "category"] == 6  # the change on 5 July is in the future
    assert props.loc[2, "category"] == -1 and props.loc[2, "available"] == 1


def test_covisit_suggests_items_that_others_touched_together():
    base = make([
        ("2015-06-25", 1, "view", 1), ("2015-06-25", 1, "view", 2),
        ("2015-06-26", 2, "view", 1), ("2015-06-26", 2, "view", 2),
        ("2015-06-27", 3, "view", 3), ("2015-06-27", 3, "view", 4),
    ])  # fmt: skip
    queries = pd.DataFrame({"visitorid": [9], "itemid": [1], "query_weight": [1.0]})
    result = covisit_candidates(base, queries, WEIGHTS, neighbors=5, per_visitor=5, max_items=50)
    assert result["itemid"].tolist() == [2]  # items 3 and 4 never appear with item 1
    assert result["covisit_rank"].tolist() == [0.0]


def test_settings_load():
    assert load_config().task["top_k"] == 20
