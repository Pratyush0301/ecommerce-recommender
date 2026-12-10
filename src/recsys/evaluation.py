"""Scoring methods on a candidate table, and their results."""

import numpy as np
import pandas as pd

from recsys.metrics import (
    bootstrap_mean,
    candidate_recall,
    paired_difference,
    per_visitor_metrics,
)
from recsys.ranker import rank_by

NO_SCORE = -1e18


def baseline_scores(frame: pd.DataFrame) -> dict[str, tuple[pd.Series, bool]]:
    """Single-source rankings: name -> (scores, higher is better).

    Items outside a source get the worst score, so each baseline ranks only its own items
    first (the top 20 are all inside the source, since sources hold at least that many).
    """
    def only(mask, values, sign=1.0):
        return pd.Series(np.where(mask, sign * values, NO_SCORE), index=frame.index)

    return {
        "popularity": (frame["pop_score"], True),
        "recently_viewed": (
            only(frame["from_recent"] == 1, frame["recent_rank"].fillna(0), -1.0),
            True,
        ),
        "covisit_only": (only(frame["from_covisit"] == 1, frame["covisit_score"]), True),
        "category_popularity": (
            only(frame["from_category"] == 1, frame["pop_score"] + frame["cat_share"]),
            True,
        ),
    }


def summarise(per_visitor: pd.DataFrame) -> dict:
    """Mean and 95% interval of each metric."""
    out = {}
    for metric in ("recall", "ndcg", "map"):
        mean, low, high = bootstrap_mean(per_visitor[metric])
        out[metric] = {"mean": round(mean, 4), "low": round(low, 4), "high": round(high, 4)}
    return out


def evaluate(
    frame: pd.DataFrame, relevant: pd.DataFrame, scorers: dict, k: int
) -> tuple[dict, dict[str, pd.DataFrame]]:
    """Metrics at k for each scorer {name: (scores, higher_is_better)} on one cutoff."""
    results, details = {}, {}
    for name, (scores, higher) in scorers.items():
        ranked = rank_by(frame, scores, descending=higher)
        per_visitor = per_visitor_metrics(ranked, relevant, k)
        details[name] = per_visitor
        results[name] = summarise(per_visitor)
    return results, details


def paired_report(details: dict[str, pd.DataFrame], challenger: str, reference: str) -> dict:
    """Challenger minus reference, per visitor, for each metric."""
    out = {}
    for metric in ("recall", "ndcg", "map"):
        mean, low, high = paired_difference(
            details[challenger][metric], details[reference][metric]
        )
        out[metric] = {"mean": round(mean, 4), "low": round(low, 4), "high": round(high, 4)}
    return out


def candidate_report(frame: pd.DataFrame, relevant: pd.DataFrame, history_items: set) -> dict:
    """How much of the target the candidate stage contains, overall and by source."""
    report = {"all_sources": round(float(candidate_recall(frame, relevant).mean()), 4)}
    for source in ("from_recent", "from_covisit", "from_popular", "from_category"):
        report[source] = round(
            float(candidate_recall(frame[frame[source] == 1], relevant).mean()), 4
        )
    seen_by_visitor = relevant.merge(
        frame[["visitorid", "itemid"]].assign(cand=1), on=["visitorid", "itemid"], how="left"
    )
    report["relevant_pairs"] = len(relevant)
    report["relevant_items_never_seen_before_cutoff"] = round(
        float((~relevant["itemid"].isin(history_items)).mean()), 4
    )
    report["relevant_pairs_in_candidates"] = int(seen_by_visitor["cand"].notna().sum())
    return report
