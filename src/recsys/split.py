"""Cutoffs, histories, targets and the visitors a cutoff is evaluated on."""

from dataclasses import dataclass

import pandas as pd

BUY_EVENTS = ("addtocart", "transaction")


@dataclass
class Slice:
    """Everything known at a cutoff, and what happened in the following horizon."""

    cutoff: pd.Timestamp
    history: pd.DataFrame  # events in the history window before the cutoff
    target: pd.DataFrame  # add-to-cart and transaction events in the horizon
    heavy: set  # visitors with too many events in the history window


def make_slice(
    events: pd.DataFrame,
    cutoff: pd.Timestamp,
    history_days: int,
    horizon_days: int,
    heavy_limit: int,
) -> Slice:
    """Cut the (time-sorted) events at ``cutoff``. Nothing at or after it enters the history."""
    start = cutoff - pd.Timedelta(days=history_days)
    end = cutoff + pd.Timedelta(days=horizon_days)
    times = events["time"]
    history = events[(times >= start) & (times < cutoff)]
    target = events[(times >= cutoff) & (times < end) & events["event"].isin(BUY_EVENTS)]
    counts = history["visitorid"].value_counts()
    heavy = set(counts[counts > heavy_limit].index)
    return Slice(cutoff, history, target, heavy)


def evaluation_visitors(sl: Slice, include_heavy: bool = False) -> pd.Index:
    """Visitors with history who add to cart or buy in the horizon."""
    seen = pd.Index(sl.history["visitorid"].unique())
    buyers = pd.Index(sl.target["visitorid"].unique())
    users = seen.intersection(buyers)
    if not include_heavy:
        users = users.difference(pd.Index(list(sl.heavy)))
    return users.sort_values()


def positives(sl: Slice, users: pd.Index) -> pd.DataFrame:
    """Distinct (visitor, item) pairs added to cart or bought in the horizon."""
    target = sl.target[sl.target["visitorid"].isin(users)]
    return target[["visitorid", "itemid"]].drop_duplicates().reset_index(drop=True)
