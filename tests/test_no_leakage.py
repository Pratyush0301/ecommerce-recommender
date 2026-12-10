import numpy as np
import pandas as pd

from recsys.candidates import FEATURES, build
from recsys.config import load_config
from recsys.split import make_slice

CUTOFF = pd.Timestamp("2015-07-01")


def synthetic_events(rng, extra_future_views):
    rows = []
    for visitor in range(1, 60):
        for _ in range(rng.integers(2, 6)):
            rows.append((
                CUTOFF - pd.Timedelta(hours=int(rng.integers(1, 24 * 20))),
                visitor, "view", int(rng.integers(1, 15)),
            ))
        rows.append((CUTOFF + pd.Timedelta(hours=int(rng.integers(1, 100))),
                     visitor, "addtocart", int(rng.integers(1, 15))))  # fmt: skip
    if extra_future_views:
        for visitor in range(1, 60):
            rows.append((CUTOFF + pd.Timedelta(hours=5), visitor, "view", 777))
    frame = pd.DataFrame(rows, columns=["time", "visitorid", "event", "itemid"])
    frame["transactionid"] = np.nan
    return frame.sort_values("time").reset_index(drop=True)


def state():
    return pd.DataFrame({
        "time": pd.to_datetime(["2015-06-01"] * 3),
        "itemid": [1, 2, 3],
        "property": ["categoryid"] * 3,
        "value": ["10", "10", "11"],
    })  # fmt: skip


def test_features_do_not_change_when_future_events_are_added():
    config = load_config()
    config.retrieval.update(popular_items=5, covisit_items=5, recent_items=5)
    results = []
    for extra in (False, True):
        rng = np.random.default_rng(0)
        events = synthetic_events(rng, extra)
        sl = make_slice(events, CUTOFF, 30, 7, 1000)
        frame, _, _ = build(sl, state(), config)
        results.append(frame.sort_values(["visitorid", "itemid"]).reset_index(drop=True))
    without, with_views = results
    assert 777 not in set(with_views["itemid"])  # a future view cannot become a candidate
    pd.testing.assert_frame_equal(without[FEATURES], with_views[FEATURES])
