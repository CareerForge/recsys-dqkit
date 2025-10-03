
from __future__ import annotations
from typing import Optional, List, Dict, Tuple
import numpy as np
import pandas as pd

from .base import Check, Result, ResultStatus
from ..dataset import RSDataset

class RepresentativenessCheck(Check):
    """
    Compare population share vs. interaction share for configured user/item group columns.

    - For each `user_groups` column in users, and each `item_groups` column in items:
        population_share = count_in_population / total_population
        interaction_share = count_in_interactions (after filters) / total_interactions
        abs_gap = |interaction_share - population_share|

    Status:
      - FAIL if any abs_gap > fail_gap (excluding groups below support).
      - WARN if any abs_gap > warn_gap (excluding groups below support).
      - WARN if required group columns missing.
    """
    name = "RepresentativenessCheck"
    requires = ["interactions"]  # users/items optional depending on which side we compute

    def __init__(
        self,
        user_groups: Optional[List[str]] = None,
        item_groups: Optional[List[str]] = None,
        min_support_count: Optional[int] = None,
        min_support_pct: Optional[float] = 0.01,    # 1% default
        warn_gap: float = 0.05,                      # 5pp
        fail_gap: float = 0.10,                      # 10pp
        split_col: Optional[str] = "split",
        split_values: Optional[List[str]] = None,    # defaults to ["train"] if present
        positive_event_types: Optional[List[str]] = None,
        unknown_label: str = "__UNKNOWN__",
    ) -> None:
        self.user_groups = user_groups or []
        self.item_groups = item_groups or []
        self.min_support_count = min_support_count
        self.min_support_pct = min_support_pct
        self.warn_gap = float(warn_gap)
        self.fail_gap = float(fail_gap)
        self.split_col = split_col
        self.split_values = split_values or ["train"]
        self.positive_event_types = positive_event_types
        self.unknown_label = unknown_label

    # ---------- helpers ----------
    def _filter_interactions(self, inter: pd.DataFrame, ds: RSDataset) -> pd.DataFrame:
        df = inter
        if self.split_col is not None and self.split_col in df.columns and self.split_values:
            df = df[df[self.split_col].astype(str).isin(self.split_values)]
        if ds.schema.event_type and ds.schema.event_type in df.columns and self.positive_event_types:
            df = df[df[ds.schema.event_type].isin(self.positive_event_types)]
        return df

    def _represent_table_users(self, ds: RSDataset, work_inter: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        if not self.user_groups:
            return {}
        if ds.users is None:
            raise ValueError("users table required when user_groups are configured.")
        idu = ds.schema.user_id
        users = ds.users
        tables = {}
        for col in self.user_groups:
            if col not in users.columns:
                # mark missing column
                tables[f"user::{col}"] = pd.DataFrame({"error":[f"Missing user column: {col}"]})
                continue
            # population counts
            pop = users[[idu, col]].copy()
            pop[col] = pop[col].fillna(self.unknown_label)
            pop_counts = pop.groupby(col)[idu].nunique().rename("population_count")
            pop_total = int(pop_counts.sum())
            pop_share = (pop_counts / max(pop_total,1)).rename("population_share")

            # interactions join
            ji = work_inter[[idu]].copy()
            ji = ji.join(pop.set_index(idu)[col], on=idu)
            ji[col] = ji[col].fillna(self.unknown_label)
            inter_counts = ji.groupby(col).size().rename("interaction_count")
            inter_total = int(inter_counts.sum())
            inter_share = (inter_counts / max(inter_total,1)).rename("interaction_share")

            # combine
            idx = pop_share.index.union(inter_share.index)
            df = pd.DataFrame(index=idx)
            df["population_count"] = pop_counts.reindex(idx).fillna(0).astype(int)
            df["population_share"] = pop_share.reindex(idx).fillna(0.0)
            df["interaction_count"] = inter_counts.reindex(idx).fillna(0).astype(int)
            df["interaction_share"] = inter_share.reindex(idx).fillna(0.0)
            df["abs_gap"] = (df["interaction_share"] - df["population_share"]).abs()

            # support threshold
            support_thr = 0
            if self.min_support_count is not None:
                support_thr = self.min_support_count
            elif self.min_support_pct is not None:
                support_thr = int(np.floor(self.min_support_pct * pop_total))
            df["below_support"] = df["population_count"] < max(1, support_thr)

            df = df.sort_values("abs_gap", ascending=False).reset_index().rename(columns={"index": col})
            tables[f"user::{col}"] = df
        return tables

    def _represent_table_items(self, ds: RSDataset, work_inter: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        if not self.item_groups:
            return {}
        if ds.items is None:
            raise ValueError("items table required when item_groups are configured.")
        idi = ds.schema.item_id
        items = ds.items
        tables = {}
        for col in self.item_groups:
            if col not in items.columns:
                tables[f"item::{col}"] = pd.DataFrame({"error":[f"Missing item column: {col}"]})
                continue
            # population counts
            pop = items[[idi, col]].copy()
            pop[col] = pop[col].fillna(self.unknown_label)
            pop_counts = pop.groupby(col)[idi].nunique().rename("population_count")
            pop_total = int(pop_counts.sum())
            pop_share = (pop_counts / max(pop_total,1)).rename("population_share")

            # interactions join
            ji = work_inter[[idi]].copy()
            ji = ji.join(pop.set_index(idi)[col], on=idi)
            ji[col] = ji[col].fillna(self.unknown_label)
            inter_counts = ji.groupby(col).size().rename("interaction_count")
            inter_total = int(inter_counts.sum())
            inter_share = (inter_counts / max(inter_total,1)).rename("interaction_share")

            idx = pop_share.index.union(inter_share.index)
            df = pd.DataFrame(index=idx)
            df["population_count"] = pop_counts.reindex(idx).fillna(0).astype(int)
            df["population_share"] = pop_share.reindex(idx).fillna(0.0)
            df["interaction_count"] = inter_counts.reindex(idx).fillna(0).astype(int)
            df["interaction_share"] = inter_share.reindex(idx).fillna(0.0)
            df["abs_gap"] = (df["interaction_share"] - df["population_share"]).abs()

            support_thr = 0
            if self.min_support_count is not None:
                support_thr = self.min_support_count
            elif self.min_support_pct is not None:
                support_thr = int(np.floor(self.min_support_pct * pop_total))
            df["below_support"] = df["population_count"] < max(1, support_thr)

            df = df.sort_values("abs_gap", ascending=False).reset_index().rename(columns={"index": col})
            tables[f"item::{col}"] = df
        return tables

    def run(self, dataset: RSDataset, **kwargs) -> Result:
        ds = dataset
        inter = ds.interactions
        ds.require_cols(inter, [ds.schema.user_id, ds.schema.item_id], "interactions")

        work_inter = self._filter_interactions(inter, ds)
        # Avoid empty interactions edge-case
        if work_inter.empty:
            return Result(self.name, ResultStatus.WARN, "No interactions after filters.", metrics={"active_interactions": 0})

        tables_user = self._represent_table_users(ds, work_inter)
        tables_item = self._represent_table_items(ds, work_inter)

        # Aggregate status across all tables
        max_gap_user = 0.0
        max_gap_item = 0.0
        missing_cols = []
        groups_below_support = 0

        for k, df in list(tables_user.items()) + list(tables_item.items()):
            if "error" in df.columns:
                missing_cols.append(k)
                continue
            # exclude below-support for gating
            if "below_support" in df.columns:
                groups_below_support += int(df["below_support"].sum())
                filt = df[~df["below_support"]]
            else:
                filt = df
            if not filt.empty:
                m = float(filt["abs_gap"].max())
                if k.startswith("user::"):
                    max_gap_user = max(max_gap_user, m)
                else:
                    max_gap_item = max(max_gap_item, m)

        status = ResultStatus.PASS_
        reasons = []
        worst_gap = max(max_gap_user, max_gap_item)
        if worst_gap > self.fail_gap:
            status = ResultStatus.FAIL; reasons.append("gap>fail")
        elif worst_gap > self.warn_gap:
            status = ResultStatus.WARN; reasons.append("gap>warn")
        if missing_cols:
            # do not override FAIL with WARN, just annotate
            reasons.append("missing_group_columns")

        summary = f"Max gaps — user={max_gap_user:.2%}, item={max_gap_item:.2%}. " + ("; ".join(reasons) if reasons else "OK")

        metrics = {
            "max_gap_user": round(max_gap_user, 6),
            "max_gap_item": round(max_gap_item, 6),
            "groups_below_support": int(groups_below_support),
            "warn_gap": self.warn_gap,
            "fail_gap": self.fail_gap,
            "filters": {
                "split_col": self.split_col if (self.split_col and self.split_col in inter.columns) else None,
                "split_values": self.split_values,
                "positive_event_types": self.positive_event_types,
            }
        }

        # Pack tables under consistent keys
        tables = {}
        tables.update(tables_user)
        tables.update(tables_item)

        return Result(self.name, status, summary, metrics=metrics, tables=tables)
