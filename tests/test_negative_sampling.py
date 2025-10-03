
import pandas as pd
from rqcheck import RSDataset
from rqcheck.checks import NegativeSamplingCheck, ResultStatus

def test_exposure_violation_fail():
    # Negatives sampled around t=100; impression at t=105 for same (u,i) should FAIL
    users = pd.DataFrame({"user_id":[1]})
    items = pd.DataFrame({"item_id":[10]})
    inter = pd.DataFrame({"user_id":[1], "item_id":[10], "timestamp":[50]})
    impressions = pd.DataFrame({"user_id":[1], "item_id":[10], "timestamp":[105]})
    ds = RSDataset.from_frames(users, items, inter, impressions)

    negatives = pd.DataFrame({"user_id":[1], "item_id":[10], "ref_ts":[100]})
    chk = NegativeSamplingCheck(neg_window_days=1)  # 1 day window; our timestamps are numeric (seconds) -> scaled to ns but relative ok
    res = chk.run(ds, negatives=negatives)
    assert res.metrics["exposed_count"] == 1
    assert res.status == ResultStatus.FAIL

def test_later_positive_warn_threshold():
    # No impressions; later interaction within window should trigger WARN if above threshold
    users = pd.DataFrame({"user_id":[1]})
    items = pd.DataFrame({"item_id":[10]})
    inter = pd.DataFrame({"user_id":[1], "item_id":[10], "timestamp":[120]})
    ds = RSDataset.from_frames(users, items, inter)

    negatives = pd.DataFrame({"user_id":[1], "item_id":[10], "ref_ts":[100]})
    chk = NegativeSamplingCheck(neg_window_days=1, warn_pct_later_positive=0.0)  # any later-positive -> WARN
    res = chk.run(ds, negatives=negatives)
    assert res.metrics["laterpos_count"] == 1
    assert res.status == ResultStatus.WARN

def test_missing_ref_time_graceful():
    users = pd.DataFrame({"user_id":[1]})
    items = pd.DataFrame({"item_id":[10]})
    inter = pd.DataFrame({"user_id":[1], "item_id":[10], "timestamp":[120]})
    impressions = None
    ds = RSDataset.from_frames(users, items, inter, impressions)

    negatives = pd.DataFrame({"user_id":[1], "item_id":[99]})
    chk = NegativeSamplingCheck(neg_window_days=1)
    res = chk.run(ds, negatives=negatives)
    # No ref time -> can't check time windows; should still PASS (no evidence) but note has_ref_time=False
    assert res.metrics["has_ref_time"] in (False, 0)
    assert res.status in (ResultStatus.PASS_, ResultStatus.WARN)
