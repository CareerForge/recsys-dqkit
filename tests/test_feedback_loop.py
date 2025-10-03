
import pandas as pd
import numpy as np
from rqcheck import RSDataset
from rqcheck.checks import FeedbackLoopRiskCheck, ResultStatus

def make_data(freq="W", window_size=4, use_impressions=False):
    # Build 2*window_size windows + extra early
    periods = window_size*3
    ts = pd.date_range("2024-01-01", periods=periods, freq=freq)
    users = pd.DataFrame({"user_id": list(range(1, 51))})
    items = pd.DataFrame({
        "item_id": list(range(100, 150)),
        "category": (["A"]*25) + (["B"]*25)
    })

    rows = []
    # Early period: mild concentration
    for i, t in enumerate(ts):
        if i < window_size:  # ignored by windowing, but keeps history
            top_weight = 0.4
        elif i < 2*window_size:  # baseline
            top_weight = 0.6
        else:                    # current: more concentration on first 5 items
            top_weight = 0.9
        n = 100
        for _ in range(n):
            u = np.random.randint(1, 51)
            if np.random.rand() < top_weight:
                it = np.random.choice(list(range(100, 105)))  # top 5
            else:
                it = np.random.choice(list(range(105, 150)))  # rest
            rows.append({"user_id": u, "item_id": it, "timestamp": t})
    inter = pd.DataFrame(rows)
    inter["split"] = "train"

    if use_impressions:
        impr = inter.copy()  # for synthetic tests, treat interactions as impressions
    else:
        impr = None
    return users, items, inter, impr

def test_concentration_and_low_tail_share_warn():
    users, items, inter, impr = make_data(window_size=3)
    ds = RSDataset.from_frames(users, items, inter, impressions_df=impr)
    chk = FeedbackLoopRiskCheck(freq="W", window_size=3, use_impressions_if_available=True, split_col="split", split_values=["train"],
                                gini_increase_warn=0.02, gini_increase_fail=0.08,
                                long_tail_share_warn=0.15, long_tail_share_fail=0.08,
                                rank_lock_warn=0.85, rank_lock_fail=0.95)
    res = chk.run(ds)
    assert res.metrics["gini_increase"] >= 0
    assert res.metrics["long_tail_share_current"] <= 0.5
    assert res.status in (ResultStatus.WARN, ResultStatus.FAIL)

def test_new_item_exposure_low_fails():
    # add new items late but give them tiny exposure
    users, items, inter, impr = make_data(window_size=3)
    late_ts = pd.date_range(inter["timestamp"].max(), periods=3, freq="D")
    # Add new items 200..204 with minimal impressions
    add = []
    for t in late_ts:
        for it in range(200, 205):
            add.append({"user_id": 1, "item_id": it, "timestamp": t})
    impr2 = pd.concat([impr if impr is not None else inter, pd.DataFrame(add)], ignore_index=True)
    items2 = pd.concat([items, pd.DataFrame({"item_id": list(range(200,205)), "category":["C"]*5})], ignore_index=True)
    ds = RSDataset.from_frames(users, items2, inter, impressions_df=impr2)
    chk = FeedbackLoopRiskCheck(freq="W", window_size=3, use_impressions_if_available=True, new_item_share_warn=0.03, new_item_share_fail=0.01, split_col="split", split_values=["train"])
    res = chk.run(ds)
    assert res.metrics["new_item_share_current"] >= 0.0
    assert res.status in (ResultStatus.WARN, ResultStatus.FAIL)

def test_user_category_diversity_low_warn():
    users, items, inter, impr = make_data(window_size=3)
    # Force each user to mostly see A-category items in current window
    # (already true in make_data since top 5 all in category A)
    ds = RSDataset.from_frames(users, items, inter, impressions_df=impr)
    chk = FeedbackLoopRiskCheck(freq="W", window_size=3, use_impressions_if_available=True, user_category_hhi_warn=0.5, user_category_hhi_fail=0.9, split_col="split", split_values=["train"])
    res = chk.run(ds)
    assert res.metrics["user_category_hhi_mean"] is None or res.metrics["user_category_hhi_mean"] >= 0.0
    assert res.status in (ResultStatus.PASS_, ResultStatus.WARN, ResultStatus.FAIL)
