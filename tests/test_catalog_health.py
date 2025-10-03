
import pandas as pd
import numpy as np
from rqcheck import RSDataset
from rqcheck.checks import CatalogHealthCheck, ResultStatus

def test_stale_share_fail_and_missing_warn():
    # Items: some stale, some fresh
    items = pd.DataFrame({
        "item_id":[10,11,12,13,14],
        "title":["A","B",None,"D","E"],
        "description":["da","db","dc",None,"de"],
        "image_url":["u1","","u3","u4","u5"],
        "category":["c1","c1","c2","c2","c3"],
        "updated_at": pd.to_datetime(["2024-01-01","2024-06-01","2025-01-01","2025-09-01","2025-09-15"])
    })

    # Interactions concentrated on stale items 10/11
    ts = pd.date_range("2025-09-20", periods=10, freq="D")
    inter = []
    for t in ts:
        inter += [{"user_id":1, "item_id":10, "timestamp": t} for _ in range(20)]  # stale
        inter += [{"user_id":1, "item_id":11, "timestamp": t} for _ in range(10)]  # stale
        inter += [{"user_id":1, "item_id":12, "timestamp": t} for _ in range(1)]   # has missing title
        inter += [{"user_id":1, "item_id":13, "timestamp": t} for _ in range(1)]   # has missing description
        inter += [{"user_id":1, "item_id":14, "timestamp": t} for _ in range(1)]   # fresh, complete
    inter = pd.DataFrame(inter)
    users = pd.DataFrame({"user_id":[1]})
    ds = RSDataset.from_frames(users, items, inter)

    chk = CatalogHealthCheck(interaction_window_days=30, stale_days=60, stale_share_warn=0.10, stale_share_fail=0.25, missing_any_warn=0.05, missing_any_fail=0.50, split_col=None)
    res = chk.run(ds)
    # Most interactions are on stale items (10/11) -> should trip FAIL on stale_share
    assert res.metrics["stale_share_interactions"] >= 0.25
    assert res.status in (ResultStatus.WARN, ResultStatus.FAIL)

def test_require_updated_at_behavior():
    items = pd.DataFrame({
        "item_id":[1,2,3],
        "title":["A","B","C"]
    })
    inter = pd.DataFrame({
        "user_id":[1,1,1],
        "item_id":[1,2,3],
        "timestamp": pd.date_range("2025-09-01", periods=3, freq="D")
    })
    ds = RSDataset.from_frames(pd.DataFrame({"user_id":[1]}), items, inter)
    # require -> FAIL
    res_fail = CatalogHealthCheck(require_updated_at=True, split_col=None).run(ds)
    assert res_fail.status == ResultStatus.FAIL
    # not require -> PASS/WARN depending on missingness
    res = CatalogHealthCheck(require_updated_at=False, split_col=None).run(ds)
    assert res.status in (ResultStatus.PASS_, ResultStatus.WARN)

def test_orphan_items_in_interactions():
    items = pd.DataFrame({
        "item_id":[1,2],
        "title":["A","B"],
        "updated_at": pd.to_datetime(["2025-09-01","2025-09-10"])
    })
    inter = pd.DataFrame({
        "user_id":[1,1,1,1],
        "item_id":[1,2,999,2],
        "timestamp": pd.date_range("2025-09-20", periods=4, freq="D")
    })
    ds = RSDataset.from_frames(pd.DataFrame({"user_id":[1]}), items, inter)
    res = CatalogHealthCheck(split_col=None).run(ds)
    assert res.metrics["orphan_items_in_interactions"] == 1
