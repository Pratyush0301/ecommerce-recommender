"""Draw the results figure from reports/final_results.json."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from recsys.config import load_config  # noqa: E402

LABELS = {
    "popularity": "Popular items",
    "category_popularity": "Popular in\nvisitor's categories",
    "covisit_only": "Similar items",
    "recently_viewed": "Recently viewed",
    "two_stage_ranker": "Two-stage ranker",
}


def main() -> None:
    """Recall@20 with 95% intervals for each method, final week, heavy visitors excluded."""
    config = load_config()
    reports = config.paths["reports_dir"]
    results = json.loads((reports / "final_results.json").read_text(encoding="utf-8"))
    variant = results["variants"]["without_heavy_visitors"]
    metrics = variant["metrics_at_k"]
    names = list(LABELS)
    means = [metrics[n]["recall"]["mean"] for n in names]
    low = [m - metrics[n]["recall"]["low"] for m, n in zip(means, names, strict=True)]
    high = [metrics[n]["recall"]["high"] - m for m, n in zip(means, names, strict=True)]
    figure, axis = plt.subplots(figsize=(8, 4))
    colours = ["#9db4cf"] * (len(names) - 1) + ["#1f3a5f"]
    axis.bar([LABELS[n] for n in names], means, yerr=[low, high], color=colours, capsize=4)
    axis.set(
        ylabel=f"Recall@{config.task['top_k']}",
        title=f"Share of next-week add-to-cart / purchase items found "
        f"({variant['visitors']} visitors, week of {variant['cutoff']})",
    )
    axis.title.set_fontsize(10)
    figure.tight_layout()
    (reports / "figures").mkdir(parents=True, exist_ok=True)
    figure.savefig(reports / "figures" / "recall_by_method.png", dpi=130)


if __name__ == "__main__":
    main()
