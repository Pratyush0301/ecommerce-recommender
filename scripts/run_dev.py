"""Development run: train the ranker at the training cutoffs and compare it with the baselines
on the development week. The final cutoff is not touched.

Settings can be overridden for experiments, for example ``--set task.history_days=60``; use
``--tag name`` to write to ``reports/dev_results_name.json`` instead of the default file.
"""

import argparse
import json
import logging

import pandas as pd
from sklearn.inspection import permutation_importance

from recsys.candidates import FEATURES
from recsys.config import load_config
from recsys.logging_utils import setup_logging
from recsys.pipeline import evaluate_cutoff, train_ranker
from recsys.seed import set_seed

logger = logging.getLogger("run_dev")


def apply_overrides(config, overrides: list[str]) -> None:
    """Change settings given as section.key=value (keeps each setting's type)."""
    for item in overrides:
        path, value = item.split("=")
        section, key = path.split(".")
        getattr(config, section)[key] = type(getattr(config, section)[key])(value)


def main() -> None:
    """Write reports/dev_results[_tag].json."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    config = load_config()
    apply_overrides(config, args.overrides)
    setup_logging(config.paths["logs_dir"])
    set_seed(config.seed)
    processed = config.paths["processed_dir"]
    last_allowed = config.cutoffs["development"] + pd.Timedelta(days=config.task["horizon_days"])
    events = pd.read_parquet(processed / "events.parquet")
    state = pd.read_parquet(processed / "item_state.parquet")
    events = events[events["time"] < last_allowed]  # nothing after the development week
    state = state[state["time"] < last_allowed]

    ranker, train_summary, _ = train_ranker(config, events, state)
    results = {"overrides": args.overrides, "train": train_summary, "variants": {}}
    for name, include_heavy in (("without_heavy_visitors", False), ("with_heavy_visitors", True)):
        cutoff = config.cutoffs["development"]
        result, frame, _ = evaluate_cutoff(config, events, state, ranker, cutoff, include_heavy)
        results["variants"][name] = result
        if not include_heavy:
            sample = frame.sample(min(100_000, len(frame)), random_state=config.seed)
            importance = permutation_importance(
                ranker.model, sample[FEATURES], sample["label"],
                scoring="average_precision", n_repeats=2, random_state=config.seed,
            )  # fmt: skip
            top = pd.Series(importance.importances_mean, index=FEATURES)
            results["feature_importance_average_precision_drop"] = (
                top.sort_values(ascending=False).round(4).head(12).to_dict()
            )
        shown = {m: v["recall"]["mean"] for m, v in result["metrics_at_k"].items()}
        logger.info("%s: recall@%d %s", name, config.task["top_k"], shown)
    suffix = f"_{args.tag}" if args.tag else ""
    target = config.paths["reports_dir"] / f"dev_results{suffix}.json"
    target.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
