"""Final evaluation at the final cutoff, with every setting frozen by the development run.

Run once. It refuses to run again unless --force is given, so a second look at the final week
(and any tuning after it) is a visible choice. The ranker is trained at the training cutoffs
only; item statistics, popularity and similarities are rebuilt from the events before the
final cutoff.
"""

import json
import logging
import sys

import pandas as pd

from recsys.config import load_config
from recsys.logging_utils import setup_logging
from recsys.pipeline import evaluate_cutoff, train_ranker
from recsys.seed import set_seed

logger = logging.getLogger("run_final")


def main() -> None:
    """Write reports/final_results.json."""
    config = load_config()
    setup_logging(config.paths["logs_dir"])
    set_seed(config.seed)
    target = config.paths["reports_dir"] / "final_results.json"
    if target.exists() and "--force" not in sys.argv:
        raise SystemExit(f"{target} exists: the final evaluation has already been run.")
    processed = config.paths["processed_dir"]
    events = pd.read_parquet(processed / "events.parquet")
    state = pd.read_parquet(processed / "item_state.parquet")
    final = config.cutoffs["final"]
    horizon = pd.Timedelta(days=config.task["horizon_days"])
    if events["time"].max() < final + horizon:
        raise SystemExit("The data does not cover the whole final week.")

    ranker, train_summary, _ = train_ranker(config, events, state)
    results = {"train": train_summary, "variants": {}}
    for name, include_heavy in (("without_heavy_visitors", False), ("with_heavy_visitors", True)):
        result, _, _ = evaluate_cutoff(config, events, state, ranker, final, include_heavy)
        results["variants"][name] = result
        shown = {m: v["recall"]["mean"] for m, v in result["metrics_at_k"].items()}
        logger.info("%s: recall@%d %s", name, config.task["top_k"], shown)
    target.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
