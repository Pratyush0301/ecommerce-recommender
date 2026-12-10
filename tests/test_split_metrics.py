import numpy as np
import pandas as pd

from recsys.metrics import candidate_recall, paired_difference, per_visitor_metrics
from recsys.split import evaluation_visitors, make_slice, positives


def events(rows):
    frame = pd.DataFrame(rows, columns=["time", "visitorid", "event", "itemid"])
    frame["time"] = pd.to_datetime(frame["time"], format="mixed")
    frame["transactionid"] = np.nan
    return frame.sort_values("time").reset_index(drop=True)


CUTOFF = pd.Timestamp("2015-07-01")


def sample_events():
    return events([
        ("2015-06-25", 1, "view", 10),
        ("2015-06-26", 1, "view", 11),
        ("2015-06-27", 2, "view", 10),
        ("2015-06-20", 3, "view", 12),  # outside a 7-day history
        ("2015-07-01 00:00", 1, "view", 99),  # exactly at the cutoff: not history
        ("2015-07-02", 1, "addtocart", 11),
        ("2015-07-03", 2, "view", 13),  # a view is not a target
        ("2015-07-04", 3, "transaction", 12),
        ("2015-07-09", 1, "addtocart", 50),  # after the horizon
    ])  # fmt: skip


def test_history_and_target_respect_the_cutoff():
    sl = make_slice(sample_events(), CUTOFF, history_days=7, horizon_days=7, heavy_limit=100)
    assert sl.history["time"].max() < CUTOFF
    assert set(sl.history["visitorid"]) == {1, 2}
    assert set(sl.target["event"]) == {"addtocart", "transaction"}
    assert set(sl.target["itemid"]) == {11, 12}


def test_evaluation_visitors_need_history_and_a_target_event():
    sl = make_slice(sample_events(), CUTOFF, 7, 7, 100)
    assert list(evaluation_visitors(sl)) == [1]  # 2 has no target, 3 has no history
    assert positives(sl, pd.Index([1])).to_dict("records") == [{"visitorid": 1, "itemid": 11}]


def test_heavy_visitors_are_flagged_and_excluded_unless_asked():
    rows = [("2015-06-30", 7, "view", i) for i in range(5)] + [("2015-07-02", 7, "addtocart", 1)]
    sl = make_slice(events(rows), CUTOFF, 7, 7, heavy_limit=3)
    assert sl.heavy == {7}
    assert len(evaluation_visitors(sl)) == 0
    assert list(evaluation_visitors(sl, include_heavy=True)) == [7]


def test_ranking_metrics_match_hand_calculation():
    relevant = pd.DataFrame({"visitorid": [1, 1, 2], "itemid": [5, 6, 9]})
    ranked = pd.DataFrame({
        "visitorid": [1, 1, 1, 2],
        "itemid": [5, 7, 6, 8],
        "rank": [0, 1, 2, 0],
    })  # fmt: skip
    result = per_visitor_metrics(ranked, relevant, k=3)
    assert result.loc[1, "recall"] == 1.0
    ideal = 1 + 1 / np.log2(3)
    assert abs(result.loc[1, "ndcg"] - (1 + 1 / np.log2(4)) / ideal) < 1e-9
    assert abs(result.loc[1, "map"] - (1 + 2 / 3) / 2) < 1e-9
    assert result.loc[2, ["recall", "ndcg", "map"]].tolist() == [0.0, 0.0, 0.0]


def test_items_ranked_beyond_k_do_not_count():
    relevant = pd.DataFrame({"visitorid": [1], "itemid": [5]})
    ranked = pd.DataFrame({"visitorid": [1, 1], "itemid": [7, 5], "rank": [0, 1]})
    assert per_visitor_metrics(ranked, relevant, k=1).loc[1, "recall"] == 0.0


def test_candidate_recall_and_paired_difference():
    relevant = pd.DataFrame({"visitorid": [1, 1], "itemid": [5, 6]})
    candidates = pd.DataFrame({"visitorid": [1], "itemid": [5]})
    assert candidate_recall(candidates, relevant).loc[1] == 0.5
    a, b = pd.Series([1.0, 1.0, 1.0]), pd.Series([0.0, 0.0, 0.0])
    assert paired_difference(a, b)[0] == 1.0
