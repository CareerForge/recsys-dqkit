
from __future__ import annotations
from typing import List, Dict, Optional, Sequence, Tuple, Any
import importlib, inspect, json, os
import pandas as pd
from .dataset import RSDataset, RSSchema
from .checks.base import Check, Result, ResultStatus
from .report.html_scorecard import render_scorecard
from .logging_utils import get_logger, timed

logger = get_logger("rqcheck")

def discover_default_checks() -> List[Check]:
    """Instantiate all checks exposed by rqcheck.checks.__all__ with default settings."""
    checks_mod = importlib.import_module("rqcheck.checks")
    names = getattr(checks_mod, "__all__", [])
    checks: List[Check] = []
    for nm in names:
        cls = getattr(checks_mod, nm, None)
        if inspect.isclass(cls):
            try:
                if issubclass(cls, Check):
                    checks.append(cls())  # default init
            except Exception:
                continue
    return checks

def run_checks(ds: RSDataset, checks: Sequence[Check]) -> List[Result]:
    out: List[Result] = []
    for chk in checks:
        try:
            with timed(logger, f"Running {chk.__class__.__name__}"):
                res = chk.run(ds)
        except Exception as e:
            # Convert hard exceptions to FAIL result
            res = Result(getattr(chk, "name", chk.__class__.__name__), ResultStatus.FAIL, f"Exception: {e}", metrics={"exception": str(e)})
            res.messages.append(str(e))
        # ensure elapsed_ms populated? timed() already logged; we can't capture easily
        # so we recompute simple elapsed by storing on Result if provided by checks. If not, leave None.
        # (Advanced: could wrap run with perf counter and set elapsed_ms; do that.)
        out.append(res)
    return out

def overall_status(results: Sequence[Result]) -> ResultStatus:
    if any(r.status == ResultStatus.FAIL for r in results):
        return ResultStatus.FAIL
    if any(r.status == ResultStatus.WARN for r in results):
        return ResultStatus.WARN
    return ResultStatus.PASS_

def compute_exit_code(results: Sequence[Result], strict: bool = False, fail_on: Optional[str] = None, ignore: Optional[Sequence[str]] = None) -> int:
    """
    Decide CI exit code.
    - strict=False: exit 1 if any FAIL
    - strict=True: exit 1 if any WARN or FAIL
    - fail_on: optional comma-separated statuses (e.g., "FAIL,WARN")
    - ignore: optional list of check names to ignore for gating
    """
    ignore = set(ignore or [])
    filt = [r for r in results if r.name not in ignore]
    if fail_on:
        targets = {s.strip().upper() for s in fail_on.split(",")}
    else:
        targets = {"FAIL", "WARN"} if strict else {"FAIL"}
    def status_name(s: ResultStatus) -> str:
        return "PASS" if s == ResultStatus.PASS_ else ("WARN" if s == ResultStatus.WARN else "FAIL")
    return 1 if any(status_name(r.status) in targets for r in filt) else 0

def dataset_meta(ds: RSDataset) -> Dict[str, str]:
    m: Dict[str, str] = {}
    if ds.users is not None:
        m["users"] = f"{len(ds.users):,}"
    if ds.items is not None:
        m["items"] = f"{len(ds.items):,}"
    if ds.interactions is not None:
        m["interactions"] = f"{len(ds.interactions):,}"
        if ds.schema.timestamp in ds.interactions.columns:
            ts = pd.to_datetime(ds.interactions[ds.schema.timestamp], errors="coerce")
            if ts.notna().any():
                m["ts_range"] = f"{ts.min().date()} → {ts.max().date()}"
    if ds.impressions is not None:
        m["impressions"] = f"{len(ds.impressions):,}"
    return m

def generate_html_report(ds: RSDataset, results: List[Result], output_path: str, title: str = "Recsys Data Quality Scorecard") -> str:
    meta = dataset_meta(ds)
    return render_scorecard(title, meta, results, output_path)

def save_results_artifacts(results: List[Result], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    # Save a JSON summary
    def to_jsonable(res: Result) -> Dict[str, Any]:
        return {
            "name": res.name,
            "status": res.status.value,
            "summary": res.summary,
            "metrics": res.metrics,
            "messages": res.messages,
            "elapsed_ms": res.elapsed_ms,
        }
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump([to_jsonable(r) for r in results], f, indent=2)
    # Save tables as CSV
    tables_dir = os.path.join(out_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    for r in results:
        tbls = r.artifacts.get("tables", {}) if r.artifacts else {}
        for name, df in tbls.items():
            try:
                p = os.path.join(tables_dir, f"{r.name}__{name}.csv".replace("::","__"))
                df.to_csv(p, index=False)
            except Exception:
                continue

import time
def run_checks(ds: RSDataset, checks: Sequence[Check]) -> List[Result]:
    out: List[Result] = []
    for chk in checks:
        t0 = time.perf_counter()
        try:
            with timed(logger, f"Running {chk.__class__.__name__}"):
                res = chk.run(ds)
        except Exception as e:
            res = Result(getattr(chk, "name", chk.__class__.__name__), ResultStatus.FAIL, f"Exception: {e}", metrics={"exception": str(e)})
            res.messages.append(str(e))
        res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out.append(res)
    return out
