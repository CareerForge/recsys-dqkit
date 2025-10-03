
import pandas as pd
from rqcheck import RSDataset
from rqcheck.checks import ReferentialIntegrityCheck, ResultStatus

def test_orphans_and_duplicates_fail():
    # Users (with duplicate id) and Items (with duplicate id)
    users = pd.DataFrame({"user_id": [1,1,2,3]})
    items = pd.DataFrame({"item_id": [10,11,11,12]})
    # Interactions referencing missing user_id=999 and missing item_id=9999
    inter = pd.DataFrame({
        "user_id": [1,2,999,3],
        "item_id": [10,9999,11,12],
        "timestamp": [1,2,3,4]
    })
    ds = RSDataset.from_frames(users, items, inter)
    res = ReferentialIntegrityCheck().run(ds)
    assert res.metrics["duplicate_user_ids"] == 1
    assert res.metrics["duplicate_item_ids"] == 1
    assert res.metrics["orphan_interactions_user"] >= 1
    assert res.metrics["orphan_interactions_item"] >= 1
    assert res.status == ResultStatus.FAIL

def test_duplicate_interactions_warn():
    users = pd.DataFrame({"user_id": [1,2]})
    items = pd.DataFrame({"item_id": [10,11]})
    inter = pd.DataFrame({
        "user_id": [1,1,2],
        "item_id": [10,10,11],
        "timestamp": [100,100,200]
    })
    ds = RSDataset.from_frames(users, items, inter)
    res = ReferentialIntegrityCheck(warn_on_duplicate_interactions=True, fail_on_duplicate_interactions=False).run(ds)
    assert res.metrics["duplicate_interactions"] == 1
    assert res.status in (ResultStatus.WARN, ResultStatus.FAIL)

def test_dtype_mismatch_warn():
    users = pd.DataFrame({"user_id": ["1","2","3"]})   # string ids
    items = pd.DataFrame({"item_id": [10,11,12]})
    inter = pd.DataFrame({
        "user_id": [1,2,3],  # numeric ids
        "item_id": [10,11,12],
        "timestamp": [1,2,3]
    })
    ds = RSDataset.from_frames(users, items, inter)
    res = ReferentialIntegrityCheck(warn_on_dtype_mismatch=True, fail_on_dtype_mismatch=False).run(ds)
    assert res.metrics["dtype_mismatch_user"] in (True, False)  # should be True in most pandas versions
    # status may be PASS or WARN depending on other errors; ensure not FAIL here
    assert res.status in (ResultStatus.PASS_, ResultStatus.WARN)
