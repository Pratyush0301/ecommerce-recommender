"""Ranking metrics, computed per visitor."""

import numpy as np
import pandas as pd


def per_visitor_metrics(ranked: pd.DataFrame, relevant: pd.DataFrame, k: int) -> pd.DataFrame:
    """Recall, NDCG and average precision at k for every visitor with relevant items.

    ``ranked`` has visitorid, itemid and rank (0 is best); ``relevant`` has visitorid, itemid.
    Visitors with nothing ranked score zero. Gains are binary.
    """
    top = ranked[ranked["rank"] < k][["visitorid", "itemid", "rank"]]
    hits = top.merge(relevant.assign(hit=1), on=["visitorid", "itemid"], how="inner")
    n_rel = relevant.groupby("visitorid").size().rename("n_relevant")
    result = n_rel.to_frame()
    discount = 1.0 / np.log2(hits["rank"] + 2)
    hits = hits.assign(discount=discount).sort_values(["visitorid", "rank"])
    hits["hit_number"] = hits.groupby("visitorid").cumcount() + 1
    hits["precision_at_hit"] = hits["hit_number"] / (hits["rank"] + 1)
    grouped = hits.groupby("visitorid")
    result["hits"] = grouped.size().reindex(result.index).fillna(0)
    result["dcg"] = grouped["discount"].sum().reindex(result.index).fillna(0)
    result["ap_sum"] = grouped["precision_at_hit"].sum().reindex(result.index).fillna(0)
    ideal = np.array(
        [(1.0 / np.log2(np.arange(2, min(n, k) + 2))).sum() for n in result["n_relevant"]]
    )
    result["recall"] = result["hits"] / result["n_relevant"]
    result["ndcg"] = result["dcg"] / ideal
    result["map"] = result["ap_sum"] / np.minimum(result["n_relevant"], k)
    return result[["recall", "ndcg", "map"]]


def candidate_recall(candidates: pd.DataFrame, relevant: pd.DataFrame) -> pd.Series:
    """Per visitor, the share of relevant items that are among their candidates."""
    found = relevant.merge(
        candidates[["visitorid", "itemid"]].drop_duplicates().assign(found=1),
        on=["visitorid", "itemid"],
        how="left",
    )
    return found.groupby("visitorid")["found"].apply(lambda s: s.notna().mean())


def paired_difference(
    a: pd.Series, b: pd.Series, draws: int = 1000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of a - b per visitor with a 95% interval, resampling visitors together."""
    diff = (a - b.reindex(a.index)).dropna()
    return bootstrap_mean(diff, draws, seed)


def bootstrap_mean(
    values: pd.Series, draws: int = 1000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean and a 95% percentile interval, resampling visitors."""
    rng = np.random.default_rng(seed)
    data = values.to_numpy()
    means = rng.choice(data, size=(draws, len(data))).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(data.mean()), float(low), float(high)
