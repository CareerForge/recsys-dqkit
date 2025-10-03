
from __future__ import annotations
from typing import Optional, List, Dict, Tuple
import numpy as np
import pandas as pd

from .base import Check, Result, ResultStatus
from ..dataset import RSDataset

def _to_dt(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.to_datetime(s, utc=False)
    return pd.to_datetime(s, errors="coerce", utc=False)

def _bucket(df: pd.DataFrame, ts_col: str, freq: str) -> pd.Series:
    return _to_dt(df[ts_col]).dt.to_period(freq).dt.to_timestamp()

def _attach_slices(df: pd.DataFrame, key_cols: List[str], join_df: Optional[pd.DataFrame], join_key: Optional[str], slice_cols: List[str], prefix: str) -> pd.DataFrame:
    """Join slice columns from a dim table onto a fact (df)."""
    out = df.copy()
    if not slice_cols:
        return out
    if join_df is None or join_key is None or join_key not in out.columns or join_key not in (join_df.columns if join_df is not None else []):
        # nothing to join
        return out
    cols = [join_key] + [c for c in slice_cols if c in join_df.columns]
    if len(cols) <= 1:
        return out
    dim = join_df[cols].copy()
    # prefix slice names to avoid collisions
    dim = dim.rename(columns={c: f"{prefix}::{c}" for c in slice_cols if c in dim.columns})
    return out.merge(dim, on=join_key, how="left")

def _summarize_slice(df: pd.DataFrame, group_cols: List[str], user_id: str, item_id: str, count_col_name: str) -> pd.DataFrame:
    """Return basic counts for a table (e.g., impressions or interactions)."""
    if not group_cols:
        return pd.DataFrame()
    g = df.groupby(group_cols, dropna=False)
    out = g.agg(
        **{
            count_col_name: (user_id, "size"),
            "unique_users": (user_id, pd.Series.nunique),
            "unique_items": (item_id, pd.Series.nunique),
        }
    ).reset_index()
    return out

class CohortSliceMetricsCheck(Check):
    """
    Slice-aware pre-train metric templates.

    What it computes per slice (and optionally per time cohort):
      - **Exposures** (if impressions present) and **interactions** counts
      - **Positive events count** (from interactions) and **CTR-like rate**: positives / exposures
      - **Unique users/items**, per-slice coverage share
      - Optional **cohorting** by time (e.g., 'W' for weekly) to visualize temporal stability

    Slices can come from:
      - user columns (joined to facts)
      - item columns (joined to facts)
      - interaction columns (already on facts)

    Status:
      - WARN/FAIL if there are small cells (rows) not meeting `min_rows_*` thresholds.
    """
    name = "CohortSliceMetricsCheck"
    requires = ["interactions"]

    def __init__(
        self,
        user_slices: Optional[List[str]] = None,
        item_slices: Optional[List[str]] = None,
        interaction_slices: Optional[List[str]] = None,
        positive_event_types: Optional[List[str]] = None,   # define "positive" interactions
        label_col: Optional[str] = None,                    # alternatively, a boolean label on interactions
        cohort_freq: Optional[str] = None,                  # e.g., "W" or "M"; None disables cohorting
        split_col: Optional[str] = "split",
        split_values: Optional[List[str]] = None,
        min_rows_warn: int = 50,
        min_rows_fail: int = 10,
        min_users_warn: int = 25,
        min_users_fail: int = 5,
        min_items_warn: int = 25,
        min_items_fail: int = 5,
        sample_rows: int = 200,
    ) -> None:
        self.user_slices = user_slices or []
        self.item_slices = item_slices or []
        self.interaction_slices = interaction_slices or []
        self.positive_event_types = positive_event_types
        self.label_col = label_col
        self.cohort_freq = cohort_freq
        self.split_col = split_col
        self.split_values = split_values or ["train"]
        self.min_rows_warn = int(min_rows_warn)
        self.min_rows_fail = int(min_rows_fail)
        self.min_users_warn = int(min_users_warn)
        self.min_users_fail = int(min_users_fail)
        self.min_items_warn = int(min_items_warn)
        self.min_items_fail = int(min_items_fail)
        self.sample_rows = int(sample_rows)

    def _filter(self, df: Optional[pd.DataFrame], ds: RSDataset) -> Optional[pd.DataFrame]:
        if df is None: return None
        out = df
        if self.split_col is not None and self.split_col in out.columns and self.split_values:
            out = out[out[self.split_col].astype(str).isin(self.split_values)]
        return out

    def run(self, dataset: RSDataset, **kwargs) -> Result:
        ds = dataset
        idu, idi, ts_col = ds.schema.user_id, ds.schema.item_id, ds.schema.timestamp
        inter = self._filter(ds.interactions, ds)
        ds.require_cols(inter, [idu, idi, ts_col], "interactions")

        # exposure base (prefer impressions when available)
        expo = self._filter(ds.impressions, ds)
        exposure_source = "impressions" if expo is not None else "interactions"
        expo = expo if expo is not None else inter

        # Attach slices
        expo_s = _attach_slices(expo, [idu, idi], ds.users, idu, self.user_slices, "user")
        expo_s = _attach_slices(expo_s, [idu, idi], ds.items, idi, self.item_slices, "item")
        # Interaction slices are already on 'inter'
        inter_s = _attach_slices(inter, [idu, idi], ds.users, idu, self.user_slices, "user")
        inter_s = _attach_slices(inter_s, [idu, idi], ds.items, idi, self.item_slices, "item")

        # Define positives
        pos_mask = pd.Series(False, index=inter_s.index)
        if self.label_col and self.label_col in inter_s.columns:
            pos_mask = inter_s[self.label_col].astype(bool).fillna(False)
        elif ds.schema.event_type and ds.schema.event_type in inter_s.columns and self.positive_event_types:
            pos_mask = inter_s[ds.schema.event_type].isin(self.positive_event_types)

        # Build group columns list
        slice_cols = []
        slice_cols += [f"user::{c}" for c in self.user_slices if c in (ds.users.columns if ds.users is not None else [])]
        slice_cols += [f"item::{c}" for c in self.item_slices if c in (ds.items.columns if ds.items is not None else [])]
        slice_cols += [c for c in self.interaction_slices if c in inter_s.columns]

        # If none configured, default to simple global slice (single row)
        if not slice_cols:
            slice_cols = ["__ALL__"]
            expo_s["__ALL__"] = "__ALL__"
            inter_s["__ALL__"] = "__ALL__"
        else:
            # ensure missing slice cols exist on both frames
            for c in slice_cols:
                if c not in expo_s.columns:
                    expo_s[c] = np.nan
                if c not in inter_s.columns:
                    inter_s[c] = np.nan

        # Optional cohorting
        cohort_col = None
        if self.cohort_freq:
            cohort_col = "__COHORT__"
            expo_s[cohort_col] = _bucket(expo_s, ts_col, self.cohort_freq)
            inter_s[cohort_col] = _bucket(inter_s, ts_col, self.cohort_freq)

        group_cols = ([cohort_col] if cohort_col else []) + slice_cols

        # Summaries
        expo_sum = _summarize_slice(expo_s, group_cols, idu, idi, "exposures")
        inter_sum = _summarize_slice(inter_s, group_cols, idu, idi, "interactions")

        # Positive counts
        pos_df = inter_s.loc[pos_mask, group_cols + [idu]].copy()
        if not pos_df.empty:
            pos_sum = pos_df.groupby(group_cols, dropna=False).agg(positives=(idu, "size")).reset_index()
        else:
            pos_sum = pd.DataFrame(columns=group_cols + ["positives"])

        # Combine
        # Start with full set from exposures or interactions
        base = expo_sum if not expo_sum.empty else inter_sum
        out = base.merge(inter_sum, on=group_cols, how="outer")
        out = out.merge(pos_sum, on=group_cols, how="outer")
        out["exposures"] = out["exposures"].fillna(0).astype(int)
        out["interactions"] = out["interactions"].fillna(0).astype(int)
        out["positives"] = out["positives"].fillna(0).astype(int)

        # Coverage shares
        total_expo = out["exposures"].sum()
        total_inter = out["interactions"].sum()
        out["expo_share"] = (out["exposures"] / total_expo) if total_expo > 0 else 0.0
        out["inter_share"] = (out["interactions"] / total_inter) if total_inter > 0 else 0.0

        # CTR-like rate
        out["ctr_like"] = np.where(out["exposures"] > 0, out["positives"] / out["exposures"], np.nan)
        # Positive share among interactions
        out["positive_share_in_interactions"] = np.where(out["interactions"] > 0, out["positives"] / out["interactions"], np.nan)

        # Sort: largest exposures first
        sort_cols = ["exposures", "interactions"]
        out = out.sort_values(sort_cols, ascending=False).reset_index(drop=True)

        # Small-cell flags
        small_warn = (out["exposures"] < self.min_rows_warn) | (out["unique_users"] < self.min_users_warn) | (out["unique_items"] < self.min_items_warn)
        small_fail = (out["exposures"] < self.min_rows_fail) | (out["unique_users"] < self.min_users_fail) | (out["unique_items"] < self.min_items_fail)

        small_tbl = out.loc[small_warn | small_fail].copy()
        small_tbl = small_tbl.head(self.sample_rows)

        # Status
        status = ResultStatus.PASS_
        reasons: List[str] = []
        if bool(small_fail.any()):
            status = ResultStatus.FAIL; reasons.append("small_cells>=fail")
        elif bool(small_warn.any()):
            status = ResultStatus.WARN; reasons.append("small_cells>=warn")

        summary = (
            f"slices={len(slice_cols)}" + (f", cohort='{self.cohort_freq}'" if self.cohort_freq else "") +
            f", exposure_source={exposure_source}. " + ("; ".join(reasons) if reasons else "OK")
        )

        metrics = {
            "slice_count": int(len(slice_cols)),
            "cohort_freq": self.cohort_freq,
            "exposure_source": exposure_source,
            "min_rows_warn": self.min_rows_warn, "min_rows_fail": self.min_rows_fail,
            "min_users_warn": self.min_users_warn, "min_users_fail": self.min_users_fail,
            "min_items_warn": self.min_items_warn, "min_items_fail": self.min_items_fail,
            "small_cell_rows": int(small_tbl.shape[0]) if not small_tbl.empty else 0,
        }

        tables: Dict[str, pd.DataFrame] = {
            "slice_metrics": out.head(self.sample_rows)
        }
        if self.cohort_freq:
            # Provide a pivot-friendly version (kept as long table; users can pivot downstream)
            tables["cohort_slice_metrics"] = out.head(self.sample_rows * 2)
        if not small_tbl.empty:
            tables["small_cells_examples"] = small_tbl

        return Result(self.name, status, summary, metrics=metrics, tables=tables)
