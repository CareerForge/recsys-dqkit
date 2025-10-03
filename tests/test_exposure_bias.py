
import pandas as pd
import numpy as np
from rqcheck import RSDataset
from rqcheck.checks import ExposureBiasCheck, ResultStatus

def make_basic_data():
    users = pd.DataFrame({"user_id":[1,2,3]})
    items = pd.DataFrame({"item_id":[10,11,12], "category":["A","A","B"]})

    # Impressions: position 1 has higher CTR by construction
    imp = []
    # item 10 mostly on pos 1, item 11 on pos 2, item 12 on pos 3
    for u in [1,2,3,4,5]:
        for pos in [1,2,3]:
            it = 10 if pos==1 else 11 if pos==2 else 12
            imp.append({"user_id":u, "item_id":it, "position":pos, "timestamp":u*10+pos})
    impressions = pd.DataFrame(imp)

    # Interactions: simulate clicks mostly for pos 1, fewer for pos 2, rare for pos 3
    inter = []
    for u in [1,2,3,4,5]:
        inter.append({"user_id":u, "item_id":10, "timestamp":100+u, "event_type":"click"})
        if u % 2 == 0:
            inter.append({"user_id":u, "item_id":11, "timestamp":100+u, "event_type":"click"})
        if u == 5:
            inter.append({"user_id":u, "item_id":12, "timestamp":100+u, "event_type":"click"})
    interactions = pd.DataFrame(inter)
    return users, items, interactions, impressions

def test_ctr_monotonic_and_low_js_pass():
    users, items, interactions, impressions = make_basic_data()
    ds = RSDataset.from_frames(users, items, interactions, impressions)
    chk = ExposureBiasCheck(positive_event_types=["click"], group_by_item_col="category", min_impressions_per_pos=3)
    res = chk.run(ds)
    assert res.metrics["has_impressions"] == 1
    # Expect decreasing CTR with position -> negative rho
    assert res.metrics["pos_ctr_spearman"] < 0
    assert res.status in (ResultStatus.PASS_, ResultStatus.WARN)

def test_missing_position_fail():
    users = pd.DataFrame({"user_id":[1]})
    items = pd.DataFrame({"item_id":[10]})
    interactions = pd.DataFrame({"user_id":[1], "item_id":[10], "timestamp":[1], "event_type":["click"]})
    impressions = pd.DataFrame({"user_id":[1], "item_id":[10], "timestamp":[1]})  # no position
    ds = RSDataset.from_frames(users, items, interactions, impressions)
    chk = ExposureBiasCheck(require_position=True)
    res = chk.run(ds)
    assert res.status == ResultStatus.FAIL

def test_divergent_items_warn_or_fail():
    # exposures favor item 10; interactions favor item 11 strongly -> high JS
    users = pd.DataFrame({"user_id":[1,2,3,4,5]})
    items = pd.DataFrame({"item_id":[10,11]})
    imp = []
    for u in users["user_id"]:
        for _ in range(10):
            imp.append({"user_id":u, "item_id":10, "position":1, "timestamp":u})
        for _ in range(2):
            imp.append({"user_id":u, "item_id":11, "position":2, "timestamp":u})
    impressions = pd.DataFrame(imp)
    interactions = []
    for u in users["user_id"]:
        for _ in range(12):
            interactions.append({"user_id":u, "item_id":11, "timestamp":100+u, "event_type":"click"})
    interactions = pd.DataFrame(interactions)

    ds = RSDataset.from_frames(users, items, interactions, impressions)
    chk = ExposureBiasCheck(positive_event_types=["click"], js_warn=0.05, js_fail=0.1)
    res = chk.run(ds)
    assert res.metrics["js_item"] is not None
    assert res.status in (ResultStatus.WARN, ResultStatus.FAIL)
