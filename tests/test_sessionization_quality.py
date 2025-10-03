
import pandas as pd
from rqcheck import RSDataset
from rqcheck.checks import SessionizationQualityCheck, ResultStatus

def test_session_quality_under_and_over_segmentation():
    users = pd.DataFrame({"user_id":[1]})
    items = pd.DataFrame({"item_id":[10,11,12,13]})
    # Build interactions: one session with a big internal gap (underseg), then two sessions with tiny gap (overseg)
    inter = pd.DataFrame([
        {"user_id":1, "item_id":10, "timestamp":0,   "session_id":"A", "split":"train"},
        {"user_id":1, "item_id":11, "timestamp":60,  "session_id":"A", "split":"train"},   # 1 min gap
        {"user_id":1, "item_id":12, "timestamp":4000, "session_id":"A", "split":"train"},  # big gap -> underseg if threshold=30 min
        {"user_id":1, "item_id":13, "timestamp":4100, "session_id":"B", "split":"train"},
        {"user_id":1, "item_id":13, "timestamp":4150, "session_id":"C", "split":"train"},  # 50s between B and C -> overseg if merge_gap=10 min
    ])
    ds = RSDataset.from_frames(users, items, inter)
    chk = SessionizationQualityCheck(expected_max_gap_minutes=30, merge_gap_minutes=10, split_col="split", split_values=["train"])
    res = chk.run(ds)
    assert res.metrics["underseg_count"] >= 1
    assert res.metrics["overseg_count"] >= 1
    assert res.status in (ResultStatus.WARN, ResultStatus.FAIL)

def test_cross_user_reuse_fails():
    users = pd.DataFrame({"user_id":[1,2]})
    items = pd.DataFrame({"item_id":[10,11]})
    inter = pd.DataFrame([
        {"user_id":1, "item_id":10, "timestamp":1, "session_id":"X"},
        {"user_id":2, "item_id":11, "timestamp":2, "session_id":"X"},  # same session id across users -> fail
    ])
    ds = RSDataset.from_frames(users, items, inter)
    chk = SessionizationQualityCheck(expected_max_gap_minutes=5, merge_gap_minutes=5, split_col=None)
    res = chk.run(ds)
    assert res.metrics["cross_user_reuse"] >= 1
    assert res.status == ResultStatus.FAIL

def test_missing_session_column_behavior():
    users = pd.DataFrame({"user_id":[1]})
    items = pd.DataFrame({"item_id":[10]})
    inter = pd.DataFrame([
        {"user_id":1, "item_id":10, "timestamp":1}
    ])
    ds = RSDataset.from_frames(users, items, inter)
    # Require session -> FAIL
    res_fail = SessionizationQualityCheck(require_session_id=True).run(ds)
    assert res_fail.status == ResultStatus.FAIL
    # Not required -> WARN and skip
    res_warn = SessionizationQualityCheck(require_session_id=False).run(ds)
    assert res_warn.status == ResultStatus.WARN
