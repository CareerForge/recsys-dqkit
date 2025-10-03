
from __future__ import annotations
from typing import Optional, List, Dict, Tuple
import numpy as np
import pandas as pd

from .base import Check, Result, ResultStatus
from ..dataset import RSDataset

def _to_int_ts(s: pd.Series) -> pd.Series:
    if np.issubdtype(s.dtype, np.datetime64):
        return s.view('int64')
    if s.dtype == object:
        try:
            dt = pd.to_datetime(s, errors="raise")
            return dt.view('int64')
        except Exception:
            pass
    # numeric -> assume seconds, convert to ns
    return (pd.to_numeric(s, errors="coerce") * 1_000_000_000).astype("Int64")

def _quantile_summary(arr: np.ndarray, qs=(0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)) -> pd.DataFrame:
    if arr.size == 0:
        return pd.DataFrame({"quantile": list(qs), "value": [0]*len(qs)})
    vals = np.quantile(arr.astype(float), qs)
    return pd.DataFrame({"quantile": list(qs), "value": vals})

class ColdStartRiskCheck(Check):
    """
    Quantify cold-start risk in training data:

    - New users/items: entities whose first interaction happens within the last `new_window_days` of the filtered split window.
    - Short histories: entities with \#interactions <= thresholds.

    Filters:
      - `split_col` + `split_values` (default: train if column exists)
      - `positive_event_types` (optional)

    Metrics reported (all computed over filtered interactions):
      - pct_new_users, pct_new_items (entity-level fraction)
      - share_interactions_new_users, share_interactions_new_items
      - pct_short_hist_users, pct_short_hist_items (entity-level)
      - user_history_quantiles, item_history_quantiles (tables)
    """
    name = "ColdStartRiskCheck"
    requires = ["interactions"]

    def __init__(
        self,
        new_window_days: float = 14.0,
        short_history_user_k: int = 3,
        short_history_item_k: int = 5,
        split_col: Optional[str] = "split",
        split_values: Optional[List[str]] = None,
        positive_event_types: Optional[List[str]] = None,
        warn_thresholds: Optional[Dict[str, float]] = None,
        fail_thresholds: Optional[Dict[str, float]] = None,
    ) -> None:
        self.new_window_days = float(new_window_days)
        self.short_history_user_k = int(short_history_user_k)
        self.short_history_item_k = int(short_history_item_k)
        self.split_col = split_col
        self.split_values = split_values or ["train"]
        self.positive_event_types = positive_event_types
        # Default thresholds (adjust as needed)
        self.warn_thresholds = warn_thresholds or {
            "pct_new_users": 0.15,
            "pct_new_items": 0.15,
            "pct_short_hist_users": 0.30,
            "pct_short_hist_items": 0.30,
        }
        self.fail_thresholds = fail_thresholds or {
            "pct_new_users": 0.30,
            "pct_new_items": 0.30,
            "pct_short_hist_users": 0.50,
            "pct_short_hist_items": 0.50,
        }

    # ---- helpers ----
    def _filter_interactions(self, inter: pd.DataFrame, ds: RSDataset) -> pd.DataFrame:
        df = inter
        if self.split_col is not None and self.split_col in df.columns and self.split_values:
            df = df[df[self.split_col].astype(str).isin(self.split_values)]
        if ds.schema.event_type and ds.schema.event_type in df.columns and self.positive_event_types:
            df = df[df[ds.schema.event_type].isin(self.positive_event_types)]
        return df

    def run(self, dataset: RSDataset, **kwargs) -> Result:
        ds = dataset
        inter = ds.interactions
        ds.require_cols(inter, [ds.schema.user_id, ds.schema.item_id, ds.schema.timestamp], "interactions")

        # Filtered interactions for analysis (typically train split)
        work = self._filter_interactions(inter, ds).copy()
        if work.empty:
            return Result(self.name, ResultStatus.WARN, "No interactions after filters.", metrics={"active_interactions": 0})

        idu, idi, ts_col = ds.schema.user_id, ds.schema.item_id, ds.schema.timestamp
        work["_ts"] = _to_int_ts(work[ts_col])

        # Define window end as the max timestamp in filtered interactions
        ts_end = int(work["_ts"].max())
        window_ns = int(self.new_window_days * 24 * 3600 * 1_000_000_000)
        cutoff = ts_end - window_ns

        # Entity first-seen timestamps (within filtered data)
        first_user = work.groupby(idu)["_ts"].min()
        first_item = work.groupby(idi)["_ts"].min()

        # Identify new entities (first seen within the window before ts_end)
        new_users = first_user[first_user >= cutoff].index
        new_items = first_item[first_item >= cutoff].index

        # Shares at entity-level
        total_users = int(first_user.shape[0])
        total_items = int(first_item.shape[0])
        pct_new_users = float(len(new_users) / max(1, total_users))
        pct_new_items = float(len(new_items) / max(1, total_items))

        # Interaction-level shares
        share_interactions_new_users = float(work[work[idu].isin(new_users)].shape[0] / max(1, work.shape[0]))
        share_interactions_new_items = float(work[work[idi].isin(new_items)].shape[0] / max(1, work.shape[0]))

        # History lengths (within filtered data)
        user_hist = work.groupby(idu).size().to_numpy()
        item_hist = work.groupby(idi).size().to_numpy()
        pct_short_hist_users = float((user_hist <= self.short_history_user_k).sum() / max(1, user_hist.size))
        pct_short_hist_items = float((item_hist <= self.short_history_item_k).sum() / max(1, item_hist.size))

        # Summaries
        user_hist_q = _quantile_summary(user_hist)
        item_hist_q = _quantile_summary(item_hist)

        # Build metrics
        metrics = {
            "new_window_days": self.new_window_days,
            "short_history_user_k": self.short_history_user_k,
            "short_history_item_k": self.short_history_item_k,
            "pct_new_users": round(pct_new_users, 6),
            "pct_new_items": round(pct_new_items, 6),
            "share_interactions_new_users": round(share_interactions_new_users, 6),
            "share_interactions_new_items": round(share_interactions_new_items, 6),
            "pct_short_hist_users": round(pct_short_hist_users, 6),
            "pct_short_hist_items": round(pct_short_hist_items, 6),
            "counts": {
                "total_users": total_users,
                "total_items": total_items,
                "new_users": int(len(new_users)),
                "new_items": int(len(new_items)),
                "interactions": int(work.shape[0]),
            },
            "filters": {
                "split_col": self.split_col if (self.split_col and self.split_col in inter.columns) else None,
                "split_values": self.split_values,
                "positive_event_types": self.positive_event_types,
            }
        }

        tables = {
            "user_history_quantiles": user_hist_q,
            "item_history_quantiles": item_hist_q,
        }

        # Also list exemplars for new users/items (top 100 by interactions)
        new_user_tbl = (
            work[work[idu].isin(new_users)]
            .groupby(idu).size().rename("interactions").reset_index()
            .sort_values("interactions", ascending=False).head(100)
        )
        new_item_tbl = (
            work[work[idi].isin(new_items)]
            .groupby(idi).size().rename("interactions").reset_index()
            .sort_values("interactions", ascending=False).head(100)
        )
        if not new_user_tbl.empty:
            tables["new_users_examples"] = new_user_tbl
        if not new_item_tbl.empty:
            tables["new_items_examples"] = new_item_tbl

        # Status logic: evaluate against warn/fail thresholds (worst among tracked metrics)
        status = ResultStatus.PASS_
        reasons = []

        def gate(metric_name: str, value: float):
            nonlocal status, reasons
            fthr = self.fail_thresholds.get(metric_name)
            wthr = self.warn_thresholds.get(metric_name)
            if fthr is not None and value >= fthr:
                status = ResultStatus.FAIL
                reasons.append(f"{metric_name}>=fail")
            elif wthr is not None and value >= wthr and status != ResultStatus.FAIL:
                status = ResultStatus.WARN
                reasons.append(f"{metric_name}>=warn")

        for m, v in [
            ("pct_new_users", pct_new_users),
            ("pct_new_items", pct_new_items),
            ("pct_short_hist_users", pct_short_hist_users),
            ("pct_short_hist_items", pct_short_hist_items),
        ]:
            gate(m, v)

        summary = (
            f"New window={self.new_window_days}d. "
            f"new_users={pct_new_users:.1%}, new_items={pct_new_items:.1%}; "
            f"short_hist_users={pct_short_hist_users:.1%} (@≤{self.short_history_user_k}), "
            f"short_hist_items={pct_short_hist_items:.1%} (@≤{self.short_history_item_k}). "
            + ("; ".join(reasons) if reasons else "OK")
        )

        return Result(self.name, status, summary, metrics=metrics, tables=tables)
