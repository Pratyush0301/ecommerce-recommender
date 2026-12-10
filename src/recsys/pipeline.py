"""Training and evaluation steps shared by the development and final runs."""

import logging
import time

import pandas as pd

from recsys.candidates import build
from recsys.config import Config
from recsys.evaluation import baseline_scores, candidate_report, evaluate, paired_report
from recsys.ranker import Ranker
from recsys.split import make_slice

logger = logging.getLogger(__name__)
BANDS = {"1-2": (0, 2), "3-9": (3, 9), "10+": (10, 10**9)}


def slice_at(config: Config, events: pd.DataFrame, cutoff: pd.Timestamp):
    """History and target at one cutoff, using the configured windows."""
    task = config.task
    return make_slice(
        events, cutoff, task["history_days"], task["horizon_days"], task["heavy_visitor_events"]
    )


def train_ranker(config: Config, events: pd.DataFrame, state: pd.DataFrame):
    """Fit the ranker on the training cutoffs. Returns the ranker, a summary and the table."""
    started, frames, visitors = time.time(), [], 0
    for cutoff in config.cutoffs["train"]:
        frame, _, users = build(slice_at(config, events, cutoff), state, config)
        frames.append(frame)
        visitors += len(users)
    table = pd.concat(frames, ignore_index=True)
    summary = {
        "cutoffs": len(frames),
        "visitor_weeks": visitors,
        "candidates": len(table),
        "positives_in_candidates": int(table["label"].sum()),
    }
    logger.info("Training table %s (%.0fs)", summary, time.time() - started)
    return Ranker(config.seed, config.ranker).fit(table), summary, table


def segment_recall(frame: pd.DataFrame, details: dict) -> dict:
    """Recall by how much history a visitor has."""
    size = frame.groupby("visitorid")["u_events"].first()
    out = {}
    for band, (low, high) in BANDS.items():
        ids = size.index[(size >= low) & (size <= high)]
        out[band] = {
            "visitors": len(ids),
            "recall": {
                method: round(float(table.loc[table.index.isin(ids), "recall"].mean()), 4)
                for method, table in details.items()
            },
        }
    return out


def evaluate_cutoff(
    config: Config,
    events: pd.DataFrame,
    state: pd.DataFrame,
    ranker: Ranker,
    cutoff: pd.Timestamp,
    include_heavy: bool,
):
    """Baselines and the ranker at one cutoff. Returns (results, candidate frame, details)."""
    sl = slice_at(config, events, cutoff)
    frame, relevant, users = build(sl, state, config, include_heavy=include_heavy)
    scorers = baseline_scores(frame)
    scorers["two_stage_ranker"] = (ranker.score(frame), True)
    metrics, details = evaluate(frame, relevant, scorers, config.task["top_k"])
    results = {
        "cutoff": str(cutoff.date()),
        "visitors": len(users),
        "heavy_visitors_in_window": len(sl.heavy),
        "candidates": len(frame),
        "candidate_recall": candidate_report(frame, relevant, set(sl.history["itemid"])),
        "metrics_at_k": metrics,
        "ranker_minus_recently_viewed": paired_report(
            details, "two_stage_ranker", "recently_viewed"
        ),
        "recall_by_history_size": segment_recall(frame, details),
    }
    return results, frame, details
