"""Assemble candidates from all sources, with the features the ranker uses."""

import numpy as np
import pandas as pd

from recsys.retrieval import (
    add_weights,
    category_candidates,
    covisit_candidates,
    item_properties,
    popularity,
    user_item_table,
)
from recsys.split import Slice, evaluation_visitors, positives

SOURCES = ["from_recent", "from_covisit", "from_popular", "from_category"]
FEATURES = [
    *SOURCES,
    "n_view", "n_atc", "n_trans", "hours_since_last", "recent_rank",
    "covisit_score", "covisit_rank",
    "pop_score", "pop_percentile", "item_weight_30d", "item_atc_30d", "item_visitors_30d",
    "cat_share", "item_available", "item_has_category",
    "u_events", "u_items", "u_days", "u_atc", "u_hours_since_last",
]  # fmt: skip


def build(
    sl: Slice,
    state: pd.DataFrame,
    config,
    include_heavy: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Index]:
    """Candidates with features for every evaluation visitor of a slice.

    Returns (candidates, relevant pairs, visitors). The candidates carry a ``label`` that is 1
    when the pair is in the target; it is for training and scoring only, never a feature.
    """
    task, r = config.task, config.retrieval
    weights = task["event_weights"]
    users = evaluation_visitors(sl, include_heavy)
    relevant = positives(sl, users)
    base = sl.history[~sl.history["visitorid"].isin(sl.heavy)]  # shared statistics skip heavy users
    properties = item_properties(state, sl.cutoff)

    pop = popularity(base, sl.cutoff, r["popularity_days"], weights)
    user_items = user_item_table(sl.history, users, sl.cutoff)
    weighted = add_weights(sl.history[sl.history["visitorid"].isin(users)], weights)
    weighted = weighted.groupby(["visitorid", "itemid"], as_index=False)["weight"].sum()
    queries = weighted.rename(columns={"weight": "query_weight"})
    queries["query_weight"] = np.log1p(queries["query_weight"])

    covisit = covisit_candidates(
        base, queries, weights, r["covisit_neighbors"], r["covisit_items"],
        r["max_items_per_visitor_for_covisit"],
    )  # fmt: skip
    category, shares = category_candidates(
        user_items, properties, pop, r["top_categories"], r["category_items"]
    )

    recent = user_items[user_items["recent_rank"] < r["recent_items"]][["visitorid", "itemid"]]
    popular = pd.MultiIndex.from_product(
        [users, pop.index[: r["popular_items"]]], names=["visitorid", "itemid"]
    ).to_frame(index=False)
    parts = {
        "from_recent": recent,
        "from_covisit": covisit[["visitorid", "itemid"]],
        "from_popular": popular,
        "from_category": category,
    }
    frame = pd.concat(
        [part.assign(**{name: 1}) for name, part in parts.items()], ignore_index=True
    )
    frame = frame.groupby(["visitorid", "itemid"], as_index=False)[SOURCES].max()
    frame[SOURCES] = frame[SOURCES].fillna(0).astype(int)
    frame = frame.merge(user_items, on=["visitorid", "itemid"], how="left")
    frame = frame.merge(covisit, on=["visitorid", "itemid"], how="left")
    frame["covisit_score"] = frame["covisit_score"].fillna(0.0)

    frame["pop_score"] = frame["itemid"].map(pop).fillna(0.0)
    frame["pop_percentile"] = frame["itemid"].map(pop.rank(pct=True, method="average")).fillna(0.0)
    stats = add_weights(base, weights).groupby("itemid").agg(
        item_weight_30d=("weight", "sum"),
        item_atc_30d=("event", lambda s: (s == "addtocart").sum()),
        item_visitors_30d=("visitorid", "nunique"),
    )
    frame = frame.merge(stats, left_on="itemid", right_index=True, how="left")
    frame[["item_weight_30d", "item_atc_30d", "item_visitors_30d"]] = frame[
        ["item_weight_30d", "item_atc_30d", "item_visitors_30d"]
    ].fillna(0.0)
    frame["category"] = frame["itemid"].map(properties["category"]).fillna(-1).astype(int)
    frame["item_has_category"] = (frame["category"] >= 0).astype(int)
    frame["item_available"] = frame["itemid"].map(properties["available"])
    frame = frame.merge(
        shares[["visitorid", "category", "cat_share"]], on=["visitorid", "category"], how="left"
    )
    frame["cat_share"] = frame["cat_share"].fillna(0.0)

    h = sl.history[sl.history["visitorid"].isin(users)]
    per_user = h.groupby("visitorid").agg(
        u_events=("event", "size"),
        u_items=("itemid", "nunique"),
        u_days=("time", lambda s: s.dt.normalize().nunique()),
        u_atc=("event", lambda s: (s == "addtocart").sum()),
        last=("time", "max"),
    )
    per_user["u_hours_since_last"] = (sl.cutoff - per_user.pop("last")) / pd.Timedelta(hours=1)
    frame = frame.merge(per_user, left_on="visitorid", right_index=True, how="left")

    labelled = relevant.assign(label=1)
    frame = frame.merge(labelled, on=["visitorid", "itemid"], how="left")
    frame["label"] = frame["label"].fillna(0).astype(int)
    return frame, relevant, users
