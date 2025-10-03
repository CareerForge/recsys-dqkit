
import pandas as pd
from rqcheck import RSDataset
from rqcheck.checks import GroupImbalanceCheck, ResultStatus

def test_missingness_fail_on_users():
    users = pd.DataFrame({
        "user_id":[1,2,3,4],
        "age":[20, None, None, 25],
        "region":["A","A","B", None],
    })
    items = pd.DataFrame({"item_id":[10,11]})
    inter = pd.DataFrame({
        "user_id":[1,2,3,4,1,2,3,4],
        "item_id":[10,10,10,11,10,10,11,11],
        "timestamp": range(8),
        "split": ["train"]*8
    })
    ds = RSDataset.from_frames(users, items, inter)

    chk = GroupImbalanceCheck(
        user_feature_cols=["age","region"],
        missing_warn=0.2, missing_fail=0.4,  # age missing 50% -> FAIL
        split_col="split", split_values=["train"]
    )
    res = chk.run(ds)
    assert res.metrics["worst_missing_rate"] >= 0.5
    assert res.status == ResultStatus.FAIL

def test_item_group_imbalance_warn():
    users = pd.DataFrame({"user_id": list(range(1, 11))})
    items = pd.DataFrame({
        "item_id":[100,101,102,103],
        "category":["A","A","B","B"]
    })
    # 70/30 interactions but population 50/50 => TVD = 0.2 (warn if thresh 0.1)
    inter = []
    # 70 interactions on A items
    for i in range(70):
        inter.append({"user_id": (i % 10) + 1, "item_id": 100 if i % 2 == 0 else 101, "timestamp": i})
    # 30 on B items
    for i in range(30):
        inter.append({"user_id": (i % 10) + 1, "item_id": 102 if i % 2 == 0 else 103, "timestamp": 100 + i})
    inter = pd.DataFrame(inter)
    ds = RSDataset.from_frames(users, items, inter)

    chk = GroupImbalanceCheck(item_groups=["category"], imbalance_warn=0.1, imbalance_fail=0.3, split_col=None)
    res = chk.run(ds)
    assert 0.19 <= res.metrics["tvd_item"] <= 0.21
    assert res.status == ResultStatus.WARN

def test_interactions_missingness_only():
    users = None
    items = None
    inter = pd.DataFrame({
        "user_id":[1,2,3],
        "item_id":[10,11,12],
        "timestamp":[1,2,3],
        "event_type":[None, "click", None],
        "notes":[None, None, None]
    })
    ds = RSDataset.from_frames(users, items, inter)
    chk = GroupImbalanceCheck(interactions_feature_cols=["event_type","notes"], missing_warn=0.5, missing_fail=0.9, split_col=None)
    res = chk.run(ds)
    assert res.metrics["worst_missing_rate"] >= 2/3
    assert res.status in (ResultStatus.WARN, ResultStatus.FAIL)
