
import pandas as pd
from rqcheck import RSDataset
from rqcheck.checks import IdentityStabilityCheck, ResultStatus

def test_user_item_instability_and_flips():
    # Users with instability in region (two rows for same user_id with different region)
    users = pd.DataFrame({
        "user_id":[1,1,2,3],
        "region":["US","CA","US","US"],
        "age_bucket":["25-34","25-34","18-24","35-44"]
    })
    # Items with instability in category (two rows per same item_id with different category)
    items = pd.DataFrame({
        "item_id":[10,10,11,12],
        "category":["A","B","B","C"],
        "brand":["X","X","Y","Z"]
    })
    # Interactions with snapshot columns that flip
    inter = pd.DataFrame([
        {"user_id":1,"item_id":10,"timestamp":1,"user_region_snap":"US","item_category_snap":"A"},
        {"user_id":1,"item_id":10,"timestamp":2,"user_region_snap":"CA","item_category_snap":"B"},  # flip both
        {"user_id":2,"item_id":11,"timestamp":3,"user_region_snap":"US","item_category_snap":"B"},
        {"user_id":3,"item_id":12,"timestamp":4,"user_region_snap":"US","item_category_snap":"C"},
    ])
    ds = RSDataset.from_frames(users, items, inter)
    chk = IdentityStabilityCheck(
        stable_user_cols=["region"],
        stable_item_cols=["category"],
        snapshot_user_cols=["user_region_snap"],
        snapshot_item_cols=["item_category_snap"],
        split_col=None
    )
    res = chk.run(ds)
    assert res.metrics["users_instability_rate"] >= 0.25
    assert res.metrics["items_instability_rate"] >= 0.25
    assert "user_snapshot_flips" in res.tables
    assert "item_snapshot_flips" in res.tables
    assert res.status in (ResultStatus.WARN, ResultStatus.FAIL)

def test_altkey_collisions():
    users = pd.DataFrame({
        "user_id":[1,2,3,4],
        "region":["US","US","CA","CA"],
        "ext_id":["A","A","B","B"]  # collisions: A -> {1,2}, B -> {3,4}
    })
    items = pd.DataFrame({
        "item_id":[10,11,12,13],
        "category":["A","A","B","B"],
        "sku":["S1","S1","S2","S3"]  # S1 maps to two item_ids
    })
    inter = pd.DataFrame([
        {"user_id":1,"item_id":10,"timestamp":1},
        {"user_id":2,"item_id":11,"timestamp":2},
        {"user_id":3,"item_id":12,"timestamp":3},
    ])
    ds = RSDataset.from_frames(users, items, inter)
    chk = IdentityStabilityCheck(alt_user_key_cols=["ext_id"], alt_item_key_cols=["sku"], split_col=None, altkey_collision_warn=2, altkey_collision_fail=3)
    res = chk.run(ds)
    assert res.metrics["max_user_altkey_collision"] >= 2
    assert res.metrics["max_item_altkey_collision"] >= 2
    assert res.status in (ResultStatus.WARN, ResultStatus.FAIL, ResultStatus.PASS_)
