
import pandas as pd
from rqcheck import RSDataset
from rqcheck.checks import ColdStartRiskCheck, ResultStatus

def make_data():
    # Users 1..10, Items 100..109
    users = pd.DataFrame({"user_id": list(range(1, 11))})
    items = pd.DataFrame({"item_id": list(range(100, 110))})
    inter = []
    # Early period: users 1..6 interact with items 100..104
    t = 0
    for u in range(1, 7):
        for i in range(100, 105):
            inter.append({"user_id": u, "item_id": i, "timestamp": t}); t += 1
    # Late period: introduce new users 7..10 and new items 105..109 near the end
    for u in range(7, 11):
        for i in range(105, 110):
            inter.append({"user_id": u, "item_id": i, "timestamp": t}); t += 1
    inter = pd.DataFrame(inter)
    # Mark all as train
    inter["split"] = "train"
    return users, items, inter

def test_cold_start_flags_new_entities_and_short_hist():
    users, items, inter = make_data()
    ds = RSDataset.from_frames(users, items, inter)

    # Window to capture the 'late period' as new (set large enough)
    chk = ColdStartRiskCheck(new_window_days=9999, short_history_user_k=3, short_history_item_k=3, split_col="split", split_values=["train"])
    res = chk.run(ds)
    # Expect some fraction of new users/items
    assert res.metrics["pct_new_users"] > 0
    assert res.metrics["pct_new_items"] > 0
    # Short histories should be non-zero
    assert res.metrics["pct_short_hist_users"] > 0
    assert res.metrics["pct_short_hist_items"] > 0
    # Status should be WARN or FAIL depending on thresholds
    assert res.status in (ResultStatus.WARN, ResultStatus.FAIL)

def test_cold_start_pass_when_no_new_and_histories_long():
    users = pd.DataFrame({"user_id": [1,2,3]})
    items = pd.DataFrame({"item_id": [10,11,12]})
    inter = []
    t = 0
    for _ in range(20):
        for u in [1,2,3]:
            for i in [10,11,12]:
                inter.append({"user_id": u, "item_id": i, "timestamp": t}); t += 1
    inter = pd.DataFrame(inter)
    inter["split"] = "train"
    ds = RSDataset.from_frames(users, items, inter)
    chk = ColdStartRiskCheck(new_window_days=0.01, short_history_user_k=1, short_history_item_k=1, split_col="split", split_values=["train"])
    res = chk.run(ds)
    assert res.metrics["pct_new_users"] == 0
    assert res.metrics["pct_new_items"] == 0
    assert res.status == ResultStatus.PASS_
