"""Stage two: a gradient-boosted model that orders each visitor's candidates."""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from recsys.candidates import FEATURES


class Ranker:
    """Scores candidates by the probability that they are added to cart or bought."""

    def __init__(self, seed: int, settings: dict) -> None:
        self.model = HistGradientBoostingClassifier(
            max_iter=settings["max_iter"],
            learning_rate=settings["learning_rate"],
            max_leaf_nodes=settings["max_leaf_nodes"],
            min_samples_leaf=settings["min_samples_leaf"],
            random_state=seed,
        )

    def fit(self, frame: pd.DataFrame) -> "Ranker":
        self.model.fit(frame[FEATURES], frame["label"])
        return self

    def score(self, frame: pd.DataFrame) -> pd.Series:
        return pd.Series(self.model.predict_proba(frame[FEATURES])[:, 1], index=frame.index)


def rank_by(frame: pd.DataFrame, scores: pd.Series, descending: bool = True) -> pd.DataFrame:
    """Rank each visitor's candidates by ``scores`` (0 is best); ties are broken by item id."""
    ordered = frame[["visitorid", "itemid"]].assign(score=scores.to_numpy())
    ordered = ordered.sort_values(
        ["visitorid", "score", "itemid"], ascending=[True, not descending, True], kind="stable"
    )
    ordered["rank"] = ordered.groupby("visitorid").cumcount()
    return ordered[["visitorid", "itemid", "rank"]]
