"""Candidate sources. Each one uses only events before the cutoff it is given."""

import numpy as np
import pandas as pd
from scipy import sparse

HOUR = pd.Timedelta(hours=1)


def add_weights(events: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    """Add a ``weight`` column: how much each kind of event says about interest."""
    return events.assign(weight=events["event"].map(weights).astype(float))


def item_properties(state: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Latest known category and availability of each item at the cutoff.

    Items without a category get -1; availability is empty when unknown.
    """
    known = state[state["time"] < cutoff]
    latest = known.groupby(["itemid", "property"])["value"].last().unstack()
    result = pd.DataFrame(index=latest.index)
    result["category"] = pd.to_numeric(latest.get("categoryid"), errors="coerce").fillna(-1)
    result["available"] = pd.to_numeric(latest.get("available"), errors="coerce")
    result["category"] = result["category"].astype("int64")
    return result


def popularity(
    base: pd.DataFrame, cutoff: pd.Timestamp, days: int, weights: dict[str, float]
) -> pd.Series:
    """Weighted event count per item over the last ``days`` days, highest first."""
    recent = base[base["time"] >= cutoff - pd.Timedelta(days=days)]
    scores = add_weights(recent, weights).groupby("itemid")["weight"].sum()
    return scores.sort_values(ascending=False, kind="stable")


def user_item_table(history: pd.DataFrame, users: pd.Index, cutoff: pd.Timestamp) -> pd.DataFrame:
    """What each visitor did with each item before the cutoff, and how recently."""
    h = history[history["visitorid"].isin(users)]
    flags = h.assign(
        n_view=(h["event"] == "view").astype(int),
        n_atc=(h["event"] == "addtocart").astype(int),
        n_trans=(h["event"] == "transaction").astype(int),
    )
    table = flags.groupby(["visitorid", "itemid"]).agg(
        n_view=("n_view", "sum"),
        n_atc=("n_atc", "sum"),
        n_trans=("n_trans", "sum"),
        last_time=("time", "max"),
    )
    table = table.reset_index()
    table["hours_since_last"] = (cutoff - table["last_time"]) / HOUR
    table["recent_rank"] = (
        table.groupby("visitorid")["last_time"].rank(ascending=False, method="first") - 1
    )
    return table.drop(columns="last_time")


def covisit_candidates(
    base: pd.DataFrame,
    queries: pd.DataFrame,
    weights: dict[str, float],
    neighbors: int,
    per_visitor: int,
    max_items: int,
    chunk: int = 2000,
) -> pd.DataFrame:
    """Items similar to what each query visitor touched, from who else touched them.

    Similarity is cosine between items over visitors (each visitor's weight shrinks with how
    many items they touched, and visitors are capped at their ``max_items`` latest items).
    ``queries`` holds visitorid, itemid and a weight for the visitor's own items.
    Returns visitorid, itemid, covisit_score, covisit_rank (0 is best).
    """
    own = add_weights(base, weights)
    own = own.sort_values("time").groupby(["visitorid", "itemid"], as_index=False).agg(
        weight=("weight", "sum"), time=("time", "max")
    )
    own = own.sort_values("time").groupby("visitorid").tail(max_items)
    sizes = own.groupby("visitorid")["itemid"].transform("size")
    own = own[sizes >= 2]
    v_codes, v_index = pd.factorize(own["visitorid"])
    i_codes, i_index = pd.factorize(own["itemid"])
    value = np.log1p(own["weight"].to_numpy()) / np.log(2 + sizes[sizes >= 2].to_numpy())
    matrix = sparse.csr_matrix(
        (value, (v_codes, i_codes)), shape=(len(v_index), len(i_index))
    ).tocsc()
    norm = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=0)).ravel())
    position = pd.Series(np.arange(len(i_index)), index=i_index)

    wanted = np.unique(queries["itemid"])
    wanted = wanted[np.isin(wanted, i_index)]
    rows, cols, sims = [], [], []
    for start in range(0, len(wanted), chunk):
        part = position[wanted[start : start + chunk]].to_numpy()
        co = (matrix[:, part].T @ matrix).tocsr()
        co = co.multiply(1.0 / norm[part][:, None]).multiply(1.0 / np.maximum(norm, 1e-9)).tocsr()
        for r in range(co.shape[0]):
            lo, hi = co.indptr[r], co.indptr[r + 1]
            data, index = co.data[lo:hi], co.indices[lo:hi]
            keep = index != part[r]
            data, index = data[keep], index[keep]
            if len(data) > neighbors:
                top = np.argpartition(-data, neighbors)[:neighbors]
                data, index = data[top], index[top]
            rows.extend([wanted[start + r]] * len(data))
            cols.extend(i_index[index])
            sims.extend(data)
    neighbour_table = pd.DataFrame({"source": rows, "itemid": cols, "sim": sims})
    pairs = queries.merge(
        neighbour_table, left_on="itemid", right_on="source", suffixes=("", "_nb")
    )
    pairs["score"] = pairs["query_weight"] * pairs["sim"]
    scores = pairs.groupby(["visitorid", "itemid_nb"], as_index=False)["score"].sum()
    scores = scores.rename(columns={"itemid_nb": "itemid", "score": "covisit_score"})
    scores["covisit_rank"] = (
        scores.groupby("visitorid")["covisit_score"].rank(ascending=False, method="first") - 1
    )
    return scores[scores["covisit_rank"] < per_visitor]


def category_candidates(
    user_items: pd.DataFrame,
    properties: pd.DataFrame,
    popular: pd.Series,
    top_categories: int,
    per_category: int,
) -> pd.DataFrame:
    """Popular items from each visitor's most-used categories, plus their category shares."""
    cats = properties["category"]
    ui = user_items.assign(category=user_items["itemid"].map(cats).fillna(-1).astype(int))
    ui = ui[ui["category"] >= 0]
    ui["events"] = ui["n_view"] + ui["n_atc"] + ui["n_trans"]
    share = ui.groupby(["visitorid", "category"])["events"].sum().rename("cat_events").reset_index()
    share["cat_share"] = share["cat_events"] / share.groupby("visitorid")["cat_events"].transform(
        "sum"
    )
    top = share.sort_values(["visitorid", "cat_events"], ascending=[True, False])
    top = top.groupby("visitorid").head(top_categories)
    pop = popular.rename("pop").reset_index()
    pop["category"] = pop["itemid"].map(cats).fillna(-1).astype(int)
    pop = pop[pop["category"] >= 0].groupby("category").head(per_category)
    return top.merge(pop[["category", "itemid"]], on="category")[["visitorid", "itemid"]], share
