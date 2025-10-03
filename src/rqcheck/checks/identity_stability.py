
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

def _per_id_distinct_counts(df: pd.DataFrame, id_col: str, cols: List[str]) -> pd.DataFrame:
    rows = []
    g = df.groupby(id_col, dropna=False)
    for c in cols:
        if c not in df.columns:
            continue
        cnt = g[c].nunique(dropna=True)
        rows.append(cnt.rename(c))
    if not rows:
        return pd.DataFrame(index=df[id_col].unique())
    out = pd.concat(rows, axis=1).fillna(0).astype(int).reset_index().rename(columns={id_col: "id"})
    return out

def _per_id_flip_counts(df: pd.DataFrame, id_col: str, ts_col: str, cols: List[str]) -> pd.DataFrame:
    if ts_col not in df.columns:
        # cannot compute flips without ordering; return zeros
        base = pd.DataFrame({id_col: df[id_col].unique()})
        for c in cols:
            base[c] = 0
        return base.rename(columns={id_col: "id"})
    work = df[[id_col, ts_col] + [c for c in cols if c in df.columns]].copy()
    work[ts_col] = _to_dt(work[ts_col])
    work = work.sort_values([id_col, ts_col])
    rows = []
    for c in cols:
        if c not in work.columns: 
            continue
        # compute transitions where both prev and curr are non-null and value changed
        s = work[[id_col, c]].copy()
        s["_prev"] = s.groupby(id_col)[c].shift(1)
        flips = (s[c].notna() & s["_prev"].notna() & (s[c] != s["_prev"])).groupby(s[id_col]).sum()
        flips.name = c
        rows.append(flips)
    if not rows:
        return pd.DataFrame({ "id": work[id_col].unique(), **{c:0 for c in cols} })
    out = pd.concat(rows, axis=1).fillna(0).astype(int).reset_index().rename(columns={id_col: "id"})
    return out

class IdentityStabilityCheck(Check):
    """
    User/item identity stability and ID reuse risk.

    It detects:
      - **Quasi-static attribute instability**: same ID linked to multiple values for columns expected to be stable
        (e.g., user region, age_bucket; item category, brand, title).
      - **Snapshot flip-flops** in interactions/impressions for provided snapshot columns.
      - **Alt-key collisions**: same external identifier mapping to multiple IDs (if configured).

    Inputs:
      - Users/items dimension tables (optional but recommended) and interactions.
      - Configure which columns are expected to be stable in dimensions, and which snapshot columns live in interactions.

    Status:
      - FAIL if instability rate (users/items) ≥ fail thresholds or if severe alt-key collisions exist.
      - WARN at warn thresholds.
    """
    name = "IdentityStabilityCheck"
    requires = ["interactions"]  # dims optional but preferred

    def __init__(
        self,
        stable_user_cols: Optional[List[str]] = None,           # in users table
        stable_item_cols: Optional[List[str]] = None,           # in items table
        snapshot_user_cols: Optional[List[str]] = None,         # in interactions/impressions
        snapshot_item_cols: Optional[List[str]] = None,         # in interactions/impressions
        alt_user_key_cols: Optional[List[str]] = None,          # external ids in users table
        alt_item_key_cols: Optional[List[str]] = None,          # external ids in items table
        split_col: Optional[str] = "split",
        split_values: Optional[List[str]] = None,
        positive_event_types: Optional[List[str]] = None,
        user_instability_warn: float = 0.02, user_instability_fail: float = 0.05,
        item_instability_warn: float = 0.02, item_instability_fail: float = 0.05,
        altkey_collision_warn: int = 5, altkey_collision_fail: int = 20,
        sample_rows: int = 200,
    ) -> None:
        self.stable_user_cols = stable_user_cols or ["region", "age_bucket"]
        self.stable_item_cols = stable_item_cols or ["category", "brand"]
        self.snapshot_user_cols = snapshot_user_cols or []
        self.snapshot_item_cols = snapshot_item_cols or []
        self.alt_user_key_cols = alt_user_key_cols or []
        self.alt_item_key_cols = alt_item_key_cols or []
        self.split_col = split_col
        self.split_values = split_values or ["train"]
        self.positive_event_types = positive_event_types
        self.user_instability_warn = float(user_instability_warn)
        self.user_instability_fail = float(user_instability_fail)
        self.item_instability_warn = float(item_instability_warn)
        self.item_instability_fail = float(item_instability_fail)
        self.altkey_collision_warn = int(altkey_collision_warn)
        self.altkey_collision_fail = int(altkey_collision_fail)
        self.sample_rows = int(sample_rows)

    def _filter(self, df: Optional[pd.DataFrame], ds: RSDataset) -> Optional[pd.DataFrame]:
        if df is None: return None
        out = df
        if self.split_col is not None and self.split_col in out.columns and self.split_values:
            out = out[out[self.split_col].astype(str).isin(self.split_values)]
        if ds.schema.event_type and ds.schema.event_type in out.columns and self.positive_event_types:
            out = out[out[ds.schema.event_type].isin(self.positive_event_types)]
        return out

    def run(self, dataset: RSDataset, **kwargs) -> Result:
        ds = dataset
        inter = self._filter(ds.interactions, ds)
        idu, idi, ts_col = ds.schema.user_id, ds.schema.item_id, ds.schema.timestamp
        ds.require_cols(ds.interactions, [idu, idi], "interactions")

        # ---------- Users dimension instability ----------
        user_dim_tbl = None
        users_instability_rate = 0.0
        user_unstable_examples = None
        if ds.users is not None and len(self.stable_user_cols) > 0:
            users = ds.users
            if idu in users.columns:
                # If there are multiple rows per user_id, evaluate distinct counts
                counts = _per_id_distinct_counts(users, idu, self.stable_user_cols)
                # "unstable" if any col has >1 distinct values
                unstable_mask = counts[self.stable_user_cols].apply(lambda r: (r > 1).any(), axis=1)
                users_instability_rate = float(unstable_mask.mean()) if len(unstable_mask) > 0 else 0.0
                user_dim_tbl = counts.rename(columns={"id":"user_id"}).sort_values(self.stable_user_cols, ascending=False)
                if unstable_mask.any():
                    user_unstable_examples = user_dim_tbl[unstable_mask.rename("m")].head(self.sample_rows)

        # ---------- Items dimension instability ----------
        item_dim_tbl = None
        items_instability_rate = 0.0
        item_unstable_examples = None
        if ds.items is not None and len(self.stable_item_cols) > 0:
            items = ds.items
            if idi in items.columns:
                counts = _per_id_distinct_counts(items, idi, self.stable_item_cols)
                unstable_mask = counts[self.stable_item_cols].apply(lambda r: (r > 1).any(), axis=1)
                items_instability_rate = float(unstable_mask.mean()) if len(unstable_mask) > 0 else 0.0
                item_dim_tbl = counts.rename(columns={"id":"item_id"}).sort_values(self.stable_item_cols, ascending=False)
                if unstable_mask.any():
                    item_unstable_examples = item_dim_tbl[unstable_mask.rename("m")].head(self.sample_rows)

        # ---------- Snapshot flips from interactions ----------
        user_flip_tbl = None; item_flip_tbl = None
        if inter is not None:
            if self.snapshot_user_cols:
                ds.require_cols(inter, [idu], "interactions")
                user_flip_tbl = _per_id_flip_counts(inter, idu, ts_col, self.snapshot_user_cols).rename(columns={"id":"user_id"})
                # add total flips per user
                user_flip_tbl["total_flips"] = user_flip_tbl[[c for c in self.snapshot_user_cols if c in user_flip_tbl.columns]].sum(axis=1)
                user_flip_tbl = user_flip_tbl.sort_values("total_flips", ascending=False).head(self.sample_rows)
            if self.snapshot_item_cols:
                ds.require_cols(inter, [idi], "interactions")
                item_flip_tbl = _per_id_flip_counts(inter, idi, ts_col, self.snapshot_item_cols).rename(columns={"id":"item_id"})
                item_flip_tbl["total_flips"] = item_flip_tbl[[c for c in self.snapshot_item_cols if c in item_flip_tbl.columns]].sum(axis=1)
                item_flip_tbl = item_flip_tbl.sort_values("total_flips", ascending=False).head(self.sample_rows)

        # ---------- Alt-key collisions ----------
        user_altkey_collisions = None; item_altkey_collisions = None
        max_user_collision = 0; max_item_collision = 0
        if ds.users is not None and self.alt_user_key_cols:
            row_list = []
            for c in self.alt_user_key_cols:
                if c in ds.users.columns:
                    m = ds.users.groupby(c)[idu].nunique(dropna=True).rename("distinct_user_ids").reset_index().sort_values("distinct_user_ids", ascending=False)
                    m = m[m["distinct_user_ids"] > 1]
                    if not m.empty:
                        m["alt_key_col"] = c
                        row_list.append(m)
            if row_list:
                user_altkey_collisions = pd.concat(row_list, ignore_index=True).sort_values("distinct_user_ids", ascending=False)
                max_user_collision = int(user_altkey_collisions["distinct_user_ids"].max())
        if ds.items is not None and self.alt_item_key_cols:
            row_list = []
            for c in self.alt_item_key_cols:
                if c in ds.items.columns:
                    m = ds.items.groupby(c)[idi].nunique(dropna=True).rename("distinct_item_ids").reset_index().sort_values("distinct_item_ids", ascending=False)
                    m = m[m["distinct_item_ids"] > 1]
                    if not m.empty:
                        m["alt_key_col"] = c
                        row_list.append(m)
            if row_list:
                item_altkey_collisions = pd.concat(row_list, ignore_index=True).sort_values("distinct_item_ids", ascending=False)
                max_item_collision = int(item_altkey_collisions["distinct_item_ids"].max())

        # ---------- Metrics & gating ----------
        metrics = {
            "users_instability_rate": float(round(users_instability_rate, 6)),
            "items_instability_rate": float(round(items_instability_rate, 6)),
            "user_instability_warn": self.user_instability_warn,
            "user_instability_fail": self.user_instability_fail,
            "item_instability_warn": self.item_instability_warn,
            "item_instability_fail": self.item_instability_fail,
            "max_user_altkey_collision": int(max_user_collision),
            "max_item_altkey_collision": int(max_item_collision),
            "altkey_collision_warn": self.altkey_collision_warn,
            "altkey_collision_fail": self.altkey_collision_fail,
        }

        status = ResultStatus.PASS_
        reasons: List[str] = []

        # Instability gates
        if users_instability_rate >= self.user_instability_fail:
            status = ResultStatus.FAIL; reasons.append("user_instability>=fail")
        elif users_instability_rate >= self.user_instability_warn and status != ResultStatus.FAIL:
            status = ResultStatus.WARN; reasons.append("user_instability>=warn")

        if items_instability_rate >= self.item_instability_fail:
            status = ResultStatus.FAIL; reasons.append("item_instability>=fail")
        elif items_instability_rate >= self.item_instability_warn and status != ResultStatus.FAIL:
            status = ResultStatus.WARN; reasons.append("item_instability>=warn")

        # Alt-key collisions
        if max_user_collision >= self.altkey_collision_fail or max_item_collision >= self.altkey_collision_fail:
            status = ResultStatus.FAIL; reasons.append("altkey_collision>=fail")
        elif (max_user_collision >= self.altkey_collision_warn or max_item_collision >= self.altkey_collision_warn) and status != ResultStatus.FAIL:
            status = ResultStatus.WARN; reasons.append("altkey_collision>=warn")

        summary = (
            f"user_instability={users_instability_rate:.1%}, item_instability={items_instability_rate:.1%}, "
            f"max_user_altkey_collision={max_user_collision}, max_item_altkey_collision={max_item_collision}. "
            + ("; ".join(reasons) if reasons else "OK")
        )

        tables: Dict[str, pd.DataFrame] = {}
        if user_dim_tbl is not None:
            tables["user_dim_distinct_counts"] = user_dim_tbl
        if item_dim_tbl is not None:
            tables["item_dim_distinct_counts"] = item_dim_tbl
        if user_unstable_examples is not None:
            tables["user_unstable_examples"] = user_unstable_examples
        if item_unstable_examples is not None:
            tables["item_unstable_examples"] = item_unstable_examples
        if user_flip_tbl is not None:
            tables["user_snapshot_flips"] = user_flip_tbl
        if item_flip_tbl is not None:
            tables["item_snapshot_flips"] = item_flip_tbl
        if user_altkey_collisions is not None and not user_altkey_collisions.empty:
            tables["user_altkey_collisions"] = user_altkey_collisions.head(self.sample_rows)
        if item_altkey_collisions is not None and not item_altkey_collisions.empty:
            tables["item_altkey_collisions"] = item_altkey_collisions.head(self.sample_rows)

        return Result(self.name, status, summary, metrics=metrics, tables=tables)
