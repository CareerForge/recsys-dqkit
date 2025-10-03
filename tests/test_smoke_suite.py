
import pandas as pd
from rqcheck import RSDataset
from rqcheck.suite import Suite
from rqcheck.checks import ReferentialIntegrityCheck, TemporalSplitLeakageCheck, DuplicateEntityCheck, PopularitySkewCheck

def make_dummy():
    users = pd.DataFrame({"user_id":[1,2,3]})
    items = pd.DataFrame({"item_id":[10,11,12]})
    inter = pd.DataFrame({
        "user_id":[1,1,2,3,3],
        "item_id":[10,10,11,12,12],
        "timestamp":[1,2,1,1,2],
    })
    return users, items, inter

def test_suite_runs():
    users, items, inter = make_dummy()
    ds = RSDataset.from_frames(users, items, inter)
    suite = Suite([
        ReferentialIntegrityCheck(),
        TemporalSplitLeakageCheck(),
        DuplicateEntityCheck(entity="items"),
        PopularitySkewCheck(),
    ])
    out = suite.run(ds, reporter="json", out_dir=".results", ci_gate=False)
    assert out["summary"]
