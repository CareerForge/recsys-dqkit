
from __future__ import annotations
from typing import Optional, List, Dict, Tuple
import numpy as np
import pandas as pd

from .base import Check, Result, ResultStatus
from ..dataset import RSDataset

def _tvd(p: pd.Series, q: pd.Series) -> float:
    """Total variation distance between two discrete distributions."""
    # align indexes
    idx = p.index.union(q.index)
    p = p.reindex(idx).fillna(0.0).astype(float)
    q = q.reindex(idx).fillna(0.0).astype(float)
    return 0.5 * float((p - q).abs().sum())

def _missingness_table(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    rows = []
    n = len(df)
    for c in cols:
        if c not in df.columns:
            rows.append({"column": c, "present": False, "non_null": 0, "total": n, "missing_rate": 1.0})
        else:
            nn = int(df[c].notna().sum())
            rows.append({"column": c, "present": True, "non_null": nn, "total": n, "missing_rate": 1.0 - (nn / max(1, n))})
    return pd.DataFrame(rows).sort_values("missing_rate", ascending=False)

class GroupImbalanceCheck(Check):
    """
    Profile group imbalance and feature missingness across users/items/interactions.

    - Missingness: overall missing rate per configured feature columns per table.
    - Imbalance: total variation distance (TVD) between population share and interaction share for group columns.

    Status:
      - FAIL if any feature missing_rate >= missing_fail.
      - WARN if any feature missing_rate >= missing_warn (and < fail).
      - FAIL/WARN if TVD >= imbalance_fail / imbalance_warn respectively (computed per group column, take worst).
    """
    name = "GroupImbalanceCheck"
    requires = ["interactions"]

    def __init__(
        self,
        user_groups: Optional[List[str]] = None,
        item_groups: Optional[List[str]] = None,
        user_feature_cols: Optional[List[str]] = None,
        item_feature_cols: Optional[List[str]] = None,
        interactions_feature_cols: Optional[List[str]] = None,
        missing_warn: float = 0.05,
        missing_fail: float = 0.10,
        imbalance_warn: float = 0.10,
        imbalance_fail: float = 0.20,
        split_col: Optional[str] = "split",
        split_values: Optional[List[str]] = None,     # default ["train"] if present
        positive_event_types: Optional[List[str]] = None,
        unknown_label: str = "__UNKNOWN__",
    ) -> None:
        self.user_groups = user_groups or []
        self.item_groups = item_groups or []
        self.user_feature_cols = user_feature_cols or []
        self.item_feature_cols = item_feature_cols or []
        self.interactions_feature_cols = interactions_feature_cols or []
        self.missing_warn = float(missing_warn)
        self.missing_fail = float(missing_fail)
        self.imbalance_warn = float(imbalance_warn)
        self.imbalance_fail = float(imbalance_fail)
        self.split_col = split_col
        self.split_values = split_values or ["train"]
        self.positive_event_types = positive_event_types
        self.unknown_label = unknown_label

    # ----- helpers -----
    def _filter_interactions(self, inter: pd.DataFrame, ds: RSDataset) -> pd.DataFrame:
        df = inter
        if self.split_col is not None and self.split_col in df.columns and self.split_values:
            df = df[df[self.split_col].astype(str).isin(self.split_values)]
        if ds.schema.event_type and ds.schema.event_type in df.columns and self.positive_event_types:
            df = df[df[ds.schema.event_type].isin(self.positive_event_types)]
        return df

    def _imbalance_user(self, ds: RSDataset, inter: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        if not self.user_groups:
            return {}
        if ds.users is None:
            raise ValueError("users table required for user_groups.")
        idu = ds.schema.user_id
        users = ds.users
        tables = {}
        for col in self.user_groups:
            if col not in users.columns:
                tables[f"user::{col}"] = pd.DataFrame({"error":[f"Missing user column: {col}"]})
                continue
            pop = users[[idu, col]].copy()
            pop[col] = pop[col].fillna(self.unknown_label)
            pop_counts = pop.groupby(col)[idu].nunique()
            P = (pop_counts / max(int(pop_counts.sum()), 1)).rename("population_share")

            ji = inter[[idu]].copy()
            ji = ji.join(pop.set_index(idu)[col], on=idu)
            ji[col] = ji[col].fillna(self.unknown_label)
            inter_counts = ji.groupby(col).size()
            Q = (inter_counts / max(int(inter_counts.sum()), 1)).rename("interaction_share")

            tvd = _tvd(P, Q)
            df = pd.concat([P, Q], axis=1).fillna(0.0)
            df["abs_diff"] = (df["interaction_share"] - df["population_share"]).abs()
            df = df.sort_values("abs_diff", ascending=False).reset_index().rename(columns={"index": col})
            df.attrs["tvd"] = tvd
            tables[f"user::{col}"] = df
        return tables

    def _imbalance_item(self, ds: RSDataset, inter: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        if not self.item_groups:
            return {}
        if ds.items is None:
            raise ValueError("items table required for item_groups.")
        idi = ds.schema.item_id
        items = ds.items
        tables = {}
        for col in self.item_groups:
            if col not in items.columns:
                tables[f"item::{col}"] = pd.DataFrame({"error":[f"Missing item column: {col}"]})
                continue
            pop = items[[idi, col]].copy()
            pop[col] = pop[col].fillna(self.unknown_label)
            pop_counts = pop.groupby(col)[idi].nunique()
            P = (pop_counts / max(int(pop_counts.sum()), 1)).rename("population_share")

            ji = inter[[idi]].copy()
            ji = ji.join(pop.set_index(idi)[col], on=idi)
            ji[col] = ji[col].fillna(self.unknown_label)
            inter_counts = ji.groupby(col).size()
            Q = (inter_counts / max(int(inter_counts.sum()), 1)).rename("interaction_share")

            tvd = _tvd(P, Q)
            df = pd.concat([P, Q], axis=1).fillna(0.0)
            df["abs_diff"] = (df["interaction_share"] - df["population_share"]).abs()
            df = df.sort_values("abs_diff", ascending=False).reset_index().rename(columns={"index": col})
            df.attrs["tvd"] = tvd
            tables[f"item::{col}"] = df
        return tables

    def run(self, dataset: RSDataset, **kwargs) -> Result:
        ds = dataset
        inter = ds.interactions
        ds.require_cols(inter, [ds.schema.user_id, ds.schema.item_id], "interactions")

        work_inter = self._filter_interactions(inter, ds)
        if work_inter.empty:
            return Result(self.name, ResultStatus.WARN, "No interactions after filters.", metrics={"active_interactions": 0})

        tables = {}

        # Missingness per table
        missing_users = missing_items = missing_inter = None
        if self.user_feature_cols and ds.users is not None:
            missing_users = _missingness_table(ds.users, self.user_feature_cols)
            tables["missingness::users"] = missing_users
        if self.item_feature_cols and ds.items is not None:
            missing_items = _missingness_table(ds.items, self.item_feature_cols)
            tables["missingness::items"] = missing_items
        if self.interactions_feature_cols:
            missing_inter = _missingness_table(work_inter, self.interactions_feature_cols)
            tables["missingness::interactions"] = missing_inter

        # Imbalance tables
        user_tables = self._imbalance_user(ds, work_inter) if self.user_groups else {}
        item_tables = self._imbalance_item(ds, work_inter) if self.item_groups else {}
        tables.update(user_tables)
        tables.update(item_tables)

        # Evaluate worst missingness and worst imbalance
        worst_missing = 0.0
        for t in [missing_users, missing_items, missing_inter]:
            if isinstance(t, pd.DataFrame) and not t.empty:
                worst_missing = max(worst_missing, float(t["missing_rate"].max()))

        worst_tvd_user = 0.0
        worst_tvd_item = 0.0
        missing_cols = []
        for k, df in list(user_tables.items()) + list(item_tables.items()):
            if "error" in df.columns:
                missing_cols.append(k)
                continue
            tvd = float(df.attrs.get("tvd", 0.0))
            if k.startswith("user::"):
                worst_tvd_user = max(worst_tvd_user, tvd)
            else:
                worst_tvd_item = max(worst_tvd_item, tvd)

        status = ResultStatus.PASS_
        reasons = []

        # Missingness gating
        if worst_missing >= self.missing_fail:
            status = ResultStatus.FAIL; reasons.append("missing>=fail")
        elif worst_missing >= self.missing_warn:
            status = ResultStatus.WARN; reasons.append("missing>=warn")

        # Imbalance gating (do not downgrade FAIL)
        worst_tvd = max(worst_tvd_user, worst_tvd_item)
        if worst_tvd >= self.imbalance_fail:
            status = ResultStatus.FAIL; reasons.append("tvd>=fail")
        elif worst_tvd >= self.imbalance_warn and status != ResultStatus.FAIL:
            status = ResultStatus.WARN; reasons.append("tvd>=warn")

        if missing_cols:
            reasons.append("missing_group_columns")

        summary = f"Worst missing={worst_missing:.2%}, TVD user={worst_tvd_user:.2%}, TVD item={worst_tvd_item:.2%}. " + ("; ".join(reasons) if reasons else "OK")

        metrics = {
            "worst_missing_rate": round(worst_missing, 6),
            "tvd_user": round(worst_tvd_user, 6),
            "tvd_item": round(worst_tvd_item, 6),
            "missing_warn": self.missing_warn,
            "missing_fail": self.missing_fail,
            "imbalance_warn": self.imbalance_warn,
            "imbalance_fail": self.imbalance_fail,
            "filters": {
                "split_col": self.split_col if (self.split_col and self.split_col in inter.columns) else None,
                "split_values": self.split_values,
                "positive_event_types": self.positive_event_types,
            }
        }

        return Result(self.name, status, summary, metrics=metrics, tables=tables)
