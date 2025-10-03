
import pandas as pd
from rqcheck import RSDataset
from rqcheck.checks import RepresentativenessCheck, ResultStatus

def test_user_group_fail_on_large_gap():
    # Population 50/50 across group
    users = pd.DataFrame({
        "user_id": list(range(1, 11)),
        "region": ["A"]*5 + ["B"]*5
    })
    items = pd.DataFrame({"item_id":[101,102,103,104]})
    # Interactions overwhelmingly from region A users
    inter = []
    # 100 interactions: 90 from A users, 10 from B users
    for i in range(90):
        inter.append({"user_id": (i % 5) + 1, "item_id": 101, "timestamp": i})
    for i in range(10):
        inter.append({"user_id": 5 + (i % 5) + 1, "item_id": 102, "timestamp": 100 + i})
    inter = pd.DataFrame(inter)
    ds = RSDataset.from_frames(users, items, inter)

    chk = RepresentativenessCheck(user_groups=["region"], warn_gap=0.05, fail_gap=0.10, split_col=None)
    res = chk.run(ds)
    assert res.metrics["max_gap_user"] >= 0.4   # 90% vs 50%
    assert res.status == ResultStatus.FAIL

def test_item_group_warn_on_moderate_gap():
    users = pd.DataFrame({"user_id":[1,2,3,4,5]})
    items = pd.DataFrame({
        "item_id":[10,11,12,13,14,15,16,17,18,19],
        "category":["A"]*5 + ["B"]*5
    })
    # Interactions skewed 60/40 favoring A
    inter = []
    # 60 interactions for A items, 40 for B items
    for i in range(60):
        inter.append({"user_id": ((i % 5) + 1), "item_id": 10 + (i % 5), "timestamp": i})
    for i in range(40):
        inter.append({"user_id": ((i % 5) + 1), "item_id": 15 + (i % 5), "timestamp": 100 + i})
    inter = pd.DataFrame(inter)
    ds = RSDataset.from_frames(users, items, inter)

    chk = RepresentativenessCheck(item_groups=["category"], warn_gap=0.05, fail_gap=0.2, split_col=None)
    res = chk.run(ds)
    assert 0.09 <= res.metrics["max_gap_item"] <= 0.11  # ~0.10
    assert res.status == ResultStatus.WARN

def test_min_support_excludes_small_groups():
    # One tiny user group 'C' -> below support; should not trigger FAIL
    users = pd.DataFrame({
        "user_id": list(range(1, 101)),
        "segment": ["A"]*49 + ["B"]*50 + ["C"]*1
    })
    items = pd.DataFrame({"item_id":[1,2]})
    # Many interactions from 'C' user to force potential gap, but excluded by min_support_pct=0.1
    inter = []
    for i in range(200):
        uid = 100  # belongs to 'C'
        inter.append({"user_id": uid, "item_id": 1, "timestamp": i})
    inter = pd.DataFrame(inter)
    ds = RSDataset.from_frames(users, items, inter)

    chk = RepresentativenessCheck(user_groups=["segment"], min_support_pct=0.1, warn_gap=0.05, fail_gap=0.1, split_col=None)
    res = chk.run(ds)
    assert res.metrics["groups_below_support"] >= 1
    # Without excluding 'C', gap would be huge; with exclusion default, should be PASS or WARN from other groups
    assert res.status in (ResultStatus.PASS_, ResultStatus.WARN)
