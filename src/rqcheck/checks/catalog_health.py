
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

class CatalogHealthCheck(Check):
    """
    Assess catalog freshness & completeness.

    What it checks:
      - Completeness of critical item fields (catalog-wide and interaction-weighted within a recent window).
      - Freshness based on an item 'updated_at' (or aliases) compared to max interaction time.
      - Share of recent interactions landing on items that are stale and/or missing any critical fields.
      - Items referenced in interactions that are missing from the catalog.
    
    Status:
      - FAIL if weighted-missing-any >= missing_any_fail, or stale_share_interactions >= stale_share_fail,
        or 'updated_at' required but missing.
      - WARN at corresponding warn thresholds.
    """
    name = "CatalogHealthCheck"
    requires = ["items"]

    def __init__(
        self,
        critical_fields: Optional[List[str]] = None,
        updated_at_cols: Optional[List[str]] = None,
        created_at_cols: Optional[List[str]] = None,
        interaction_window_days: int = 30,
        split_col: Optional[str] = "split",
        split_values: Optional[List[str]] = None,   # defaults to ["train"] if present
        positive_event_types: Optional[List[str]] = None,
        missing_any_warn: float = 0.10,
        missing_any_fail: float = 0.30,
        stale_days: int = 30,
        stale_share_warn: float = 0.15,
        stale_share_fail: float = 0.30,
        require_updated_at: bool = False,
        sample_rows: int = 200,
    ) -> None:
        self.critical_fields = critical_fields or ["title","description","image_url","category"]
        self.updated_at_cols = updated_at_cols or ["updated_at","last_updated","last_modified","modified_at","mtime"]
        self.created_at_cols = created_at_cols or ["created_at","create_time","ctime"]
        self.interaction_window_days = int(interaction_window_days)
        self.split_col = split_col
        self.split_values = split_values or ["train"]
        self.positive_event_types = positive_event_types
        self.missing_any_warn = float(missing_any_warn)
        self.missing_any_fail = float(missing_any_fail)
        self.stale_days = int(stale_days)
        self.stale_share_warn = float(stale_share_warn)
        self.stale_share_fail = float(stale_share_fail)
        self.require_updated_at = bool(require_updated_at)
        self.sample_rows = int(sample_rows)

    # -------- helpers --------
    def _filter_interactions(self, inter: Optional[pd.DataFrame], ds: RSDataset) -> Optional[pd.DataFrame]:
        if inter is None:
            return None
        df = inter
        if self.split_col is not None and self.split_col in df.columns and self.split_values:
            df = df[df[self.split_col].astype(str).isin(self.split_values)]
        if ds.schema.event_type and ds.schema.event_type in df.columns and self.positive_event_types:
            df = df[df[ds.schema.event_type].isin(self.positive_event_types)]
        return df

    def _resolve_time_cols(self, items: pd.DataFrame) -> Dict[str, Optional[str]]:
        upd = next((c for c in self.updated_at_cols if c in items.columns), None)
        crt = next((c for c in self.created_at_cols if c in items.columns), None)
        return {"updated_at": upd, "created_at": crt}

    def run(self, dataset: RSDataset, **kwargs) -> Result:
        ds = dataset
        if ds.items is None:
            return Result(self.name, ResultStatus.FAIL, "Items (catalog) table is required.", metrics={"missing_items_table": True})
        items = ds.items
        idi = ds.schema.item_id
        ds.require_cols(items, [idi], "items")

        inter = self._filter_interactions(ds.interactions, ds)

        # Determine updated_at / created_at columns
        tcols = self._resolve_time_cols(items)
        upd_col, crt_col = tcols.get("updated_at"), tcols.get("created_at")

        if upd_col is None and self.require_updated_at:
            return Result(self.name, ResultStatus.FAIL, "No updated_at column found in items and require_updated_at=True.", metrics={"missing_updated_at": True})

        # Compute reference 'now' from interactions' max timestamp if possible; else from updated_at max; else None
        ref_ts = None
        if inter is not None and ds.schema.timestamp in inter.columns:
            ref_ts = _to_dt(inter[ds.schema.timestamp]).max()
        if ref_ts is pd.NaT or ref_ts is None:
            if upd_col is not None:
                ref_ts = _to_dt(items[upd_col]).max()
        # If still None, fall back to current pandas Timestamp.now() (naive)
        if ref_ts is None or pd.isna(ref_ts):
            ref_ts = pd.Timestamp.now()

        # Interaction window for weighting
        item_shares = None
        window_start = ref_ts - pd.Timedelta(days=self.interaction_window_days)
        if inter is not None and ds.schema.timestamp in inter.columns:
            ts = _to_dt(inter[ds.schema.timestamp])
            inter_win = inter[ts >= window_start]
            if not inter_win.empty:
                counts = inter_win.groupby(idi).size().astype(float)
                total = counts.sum()
                if total > 0:
                    item_shares = (counts / total)
        # Coverage (completeness) per field
        field_rows = []
        any_missing_mask = pd.Series(False, index=items.index)
        for c in self.critical_fields:
            present = c in items.columns
            if present:
                miss = items[c].isna() | (items[c].astype(str).str.len() == 0)
                any_missing_mask = any_missing_mask | miss
                missing_rate = float(miss.mean())
                weighted_missing = None
                if item_shares is not None:
                    weighted_missing = float(item_shares.reindex(items[idi]).fillna(0.0)[miss].sum())
            else:
                # Entire column missing -> 100% missing; mark as missing for all
                miss = pd.Series(True, index=items.index)
                any_missing_mask = any_missing_mask | miss
                missing_rate = 1.0
                weighted_missing = float(item_shares.sum()) if item_shares is not None else None
            field_rows.append({
                "field": c, "present": present, "missing_rate_catalog": round(missing_rate, 6),
                "weighted_missing_rate": None if weighted_missing is None else round(weighted_missing, 6)
            })
        field_tbl = pd.DataFrame(field_rows).sort_values("missing_rate_catalog", ascending=False)

        # Any-critical missing aggregates
        missing_any_rate_catalog = float(any_missing_mask.mean())
        weighted_missing_any = None
        if item_shares is not None:
            weighted_missing_any = float(item_shares.reindex(items[idi]).fillna(0.0)[any_missing_mask].sum())

        # Freshness metrics
        stale_share_interactions = None
        stale_item_pct = None
        freshness_tbl = None
        stale_examples = None
        if upd_col is not None:
            ages = (ref_ts - _to_dt(items[upd_col])).dt.total_seconds() / (3600*24)
            items["_age_days"] = ages
            stale_mask = items["_age_days"] >= self.stale_days
            stale_item_pct = float(stale_mask.mean())
            # Weighted share of interactions on stale items
            if item_shares is not None:
                stale_share_interactions = float(item_shares.reindex(items[idi]).fillna(0.0)[stale_mask].sum())
            # Freshness summary
            qs = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]
            if ages.notna().any():
                qvals = np.quantile(ages.dropna().to_numpy(), qs)
                freshness_tbl = pd.DataFrame({"quantile": qs, "age_days": qvals})
            # Examples
            if stale_mask.any():
                sort_idx = items[stale_mask].sort_values("_age_days", ascending=False).index
                stale_examples = items.loc[sort_idx, [idi, upd_col, "_age_days"]].head(self.sample_rows)

        # Items referenced in interactions but missing from catalog
        orphan_items_count = 0
        orphan_items_table = None
        if inter is not None:
            inter_items = inter[idi] if idi in inter.columns else pd.Series([], dtype=items[idi].dtype)
            orphan_ids = pd.Index(inter_items.unique()).difference(items[idi])
            orphan_items_count = int(orphan_ids.size)
            if orphan_ids.size > 0:
                orphan_items_table = pd.DataFrame({idi: list(orphan_ids)})[: self.sample_rows]

        # Top offenders: popular items missing any critical fields
        offenders_tbl = None
        if item_shares is not None:
            offenders_ids = items.loc[any_missing_mask, idi]
            if not offenders_ids.empty:
                off = item_shares.reindex(offenders_ids).fillna(0.0).sort_values(ascending=False).head(self.sample_rows)
                offenders_tbl = pd.DataFrame({idi: off.index, "interaction_share": off.values})

        # Metrics & gating
        metrics = {
            "window_days": self.interaction_window_days,
            "stale_days": self.stale_days,
            "missing_any_rate_catalog": round(float(missing_any_rate_catalog), 6),
            "weighted_missing_any": None if weighted_missing_any is None else round(float(weighted_missing_any), 6),
            "stale_share_interactions": None if stale_share_interactions is None else round(float(stale_share_interactions), 6),
            "stale_item_pct_catalog": None if stale_item_pct is None else round(float(stale_item_pct), 6),
            "orphan_items_in_interactions": int(orphan_items_count),
            "resolved_updated_at_col": upd_col,
            "resolved_created_at_col": crt_col,
        }

        status = ResultStatus.PASS_
        reasons: List[str] = []

        # Missing gating
        if weighted_missing_any is not None:
            if weighted_missing_any >= self.missing_any_fail:
                status = ResultStatus.FAIL; reasons.append("weighted_missing_any>=fail")
            elif weighted_missing_any >= self.missing_any_warn and status != ResultStatus.FAIL:
                status = ResultStatus.WARN; reasons.append("weighted_missing_any>=warn")

        # Freshness gating
        if stale_share_interactions is not None:
            if stale_share_interactions >= self.stale_share_fail:
                status = ResultStatus.FAIL; reasons.append("stale_share_interactions>=fail")
            elif stale_share_interactions >= self.stale_share_warn and status != ResultStatus.FAIL:
                status = ResultStatus.WARN; reasons.append("stale_share_interactions>=warn")

        summary = " | ".join(filter(None, [
            f"Fields missing(any) [catalog]={missing_any_rate_catalog:.1%}" + (f", weighted={weighted_missing_any:.1%}" if weighted_missing_any is not None else ""),
            (f"Stale_share={stale_share_interactions:.1%}" if stale_share_interactions is not None else "No freshness column"),
            (f"Orphan items in interactions={orphan_items_count}" if inter is not None else "No interactions provided"),
            ("Reasons: " + ", ".join(reasons)) if reasons else "OK"
        ]))

        tables: Dict[str, pd.DataFrame] = {
            "critical_field_missingness": field_tbl
        }
        if freshness_tbl is not None:
            tables["freshness_age_quantiles"] = freshness_tbl
        if stale_examples is not None:
            tables["stale_items_examples"] = stale_examples
        if orphan_items_table is not None:
            tables["orphan_items_examples"] = orphan_items_table
        if offenders_tbl is not None:
            tables["popular_items_missing_any_examples"] = offenders_tbl

        return Result(self.name, status, summary, metrics=metrics, tables=tables)
