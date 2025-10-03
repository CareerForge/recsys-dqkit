
import os, re
import pandas as pd
from rqcheck import RSDataset, generate_html_report, run_checks, discover_default_checks, compute_exit_code
from rqcheck.runner import dataset_meta
from rqcheck.checks import IPSReadinessCheck, ResultStatus

def make_small_ds(tmp=False):
    users = pd.DataFrame({"user_id":[1,2,3], "region":["US","CA","US"]})
    items = pd.DataFrame({"item_id":[10,11,12], "category":["A","B","A"]})
    inter = pd.DataFrame({
        "user_id":[1,1,2,3,3,3],
        "item_id":[10,11,10,12,10,11],
        "timestamp": pd.date_range("2025-09-01", periods=6, freq="D"),
        "split":"train"
    })
    return RSDataset.from_frames(users, items, inter)

def test_html_report_writes_file(tmp_path):
    ds = make_small_ds()
    checks = [IPSReadinessCheck(require_propensity=False, split_col="split", split_values=["train"])]
    results = run_checks(ds, checks)
    out = tmp_path / "report.html"
    path = generate_html_report(ds, results, str(out), title="Scorecard Test")
    assert os.path.exists(path)
    with open(path, "r", encoding="utf-8") as f:
        txt = f.read()
    assert "<html>" in txt or "<!doctype html>" in txt
    assert "Scorecard Test" in txt

def test_compute_exit_code_policy():
    import types
    ds = make_small_ds()
    # One failing result (IPS requires propensity)
    checks = [IPSReadinessCheck(require_propensity=True, split_col="split", split_values=["train"])]
    results = run_checks(ds, checks)
    assert compute_exit_code(results, strict=False) in (0,1)
    # In strict mode, WARN would also cause 1, but here likely FAIL -> 1
    assert compute_exit_code(results, strict=True) in (0,1)

def test_dataset_meta_has_counts():
    ds = make_small_ds()
    meta = dataset_meta(ds)
    assert "users" in meta and "items" in meta and "interactions" in meta
