
from __future__ import annotations
from typing import Optional, List, Dict, Tuple
import numpy as np
import pandas as pd

from .base import Check, Result, ResultStatus
from ..dataset import RSDataset

def _dtype_kind(s: pd.Series) -> str:
    dt = s.dtype
    if pd.api.types.is_integer_dtype(dt) or pd.api.types.is_float_dtype(dt):
        return "numeric"
    if pd.api.types.is_string_dtype(dt) or pd.api.types.is_object_dtype(dt):
        return "string"
    if pd.api.types.is_datetime64_any_dtype(dt):
        return "datetime"
    if pd.api.types.is_categorical_dtype(dt):
        return "categorical"
    return str(dt)

class ReferentialIntegrityCheck(Check):
    """
    Comprehensive RS schema referential integrity:
      - Users/items table primary-key uniqueness.
      - Orphan references in interactions/impressions to missing users/items.
      - Null ID values in any table.
      - Duplicate interactions across (user_id, item_id, timestamp).
      - ID dtype-category mismatches across tables (numeric vs string vs datetime vs ...).

    Status:
      - FAIL on any duplicates in users/items, orphans (when the corresponding dim is provided), or null IDs.
      - WARN on duplicate interactions (configurable) and dtype-category mismatches (configurable).
    """
    name = "ReferentialIntegrityCheck"
    requires: List[str] = ["interactions"]  # dims optional but recommended

    def __init__(
        self,
        check_impressions: bool = True,
        warn_on_duplicate_interactions: bool = True,
        fail_on_duplicate_interactions: bool = False,
        warn_on_dtype_mismatch: bool = True,
        fail_on_dtype_mismatch: bool = False,
        sample_rows: int = 200,
    ) -> None:
        self.check_impressions = bool(check_impressions)
        self.warn_on_duplicate_interactions = bool(warn_on_duplicate_interactions)
        self.fail_on_duplicate_interactions = bool(fail_on_duplicate_interactions)
        self.warn_on_dtype_mismatch = bool(warn_on_dtype_mismatch)
        self.fail_on_dtype_mismatch = bool(fail_on_dtype_mismatch)
        self.sample_rows = int(sample_rows)

    def run(self, dataset: RSDataset, **kwargs) -> Result:
        ds = dataset
        idu, idi = ds.schema.user_id, ds.schema.item_id

        # ------ Validate required columns presence ------
        inter = ds.interactions
        ds.require_cols(inter, [idu, idi], "interactions")

        # ------ Primary key uniqueness in users/items ------
        duplicate_user_ids = duplicate_item_ids = 0
        dup_user_values = pd.DataFrame()
        dup_item_values = pd.DataFrame()

        null_user_ids_users = null_item_ids_items = 0

        if ds.users is not None:
            ds.require_cols(ds.users, [idu], "users")
            null_user_ids_users = int(ds.users[idu].isna().sum())
            if null_user_ids_users > 0:
                dup_user_values = ds.users[ds.users[idu].isna()].head(self.sample_rows)
            duplicate_user_ids = int(ds.users.duplicated([idu]).sum())
            if duplicate_user_ids > 0:
                # list offending ids
                offenders = ds.users[ds.users.duplicated([idu], keep=False)][idu].value_counts().reset_index()
                offenders.columns = [idu, "count"]
                dup_user_values = offenders.head(self.sample_rows)

        if ds.items is not None:
            ds.require_cols(ds.items, [idi], "items")
            null_item_ids_items = int(ds.items[idi].isna().sum())
            if null_item_ids_items > 0:
                dup_item_values = ds.items[ds.items[idi].isna()].head(self.sample_rows)
            duplicate_item_ids = int(ds.items.duplicated([idi]).sum())
            if duplicate_item_ids > 0:
                offenders = ds.items[ds.items.duplicated([idi], keep=False)][idi].value_counts().reset_index()
                offenders.columns = [idi, "count"]
                dup_item_values = offenders.head(self.sample_rows)

        # ------ Orphan references in interactions ------
        inter_null_user_ids = int(inter[idu].isna().sum())
        inter_null_item_ids = int(inter[idi].isna().sum())

        orphan_interactions_user = orphan_interactions_item = 0
        orphan_interactions_samples = pd.DataFrame()
        if ds.users is not None:
            missing_u = ~inter[idu].isin(ds.users[idu])
            orphan_interactions_user = int(missing_u.sum())
        if ds.items is not None:
            missing_i = ~inter[idi].isin(ds.items[idi])
            orphan_interactions_item = int(missing_i.sum())
        if (ds.users is not None or ds.items is not None) and (orphan_interactions_user > 0 or orphan_interactions_item > 0):
            mask = pd.Series(False, index=inter.index)
            if ds.users is not None:
                mask = mask | missing_u
            if ds.items is not None:
                mask = mask | missing_i
            orphan_interactions_samples = inter.loc[mask, [idu, idi]].head(self.sample_rows)

        # ------ Impressions orphans (optional) ------
        orphan_impressions_user = orphan_impressions_item = 0
        orphan_impressions_samples = pd.DataFrame()
        if self.check_impressions and ds.impressions is not None:
            imp = ds.impressions
            cols = [idu, idi]
            present_cols = [c for c in cols if c in imp.columns]
            if present_cols:
                # Columns might be missing in impressions; guard accordingly
                if idu in present_cols and ds.users is not None:
                    orphan_impressions_user = int((~imp[idu].isin(ds.users[idu])).sum())
                if idi in present_cols and ds.items is not None:
                    orphan_impressions_item = int((~imp[idi].isin(ds.items[idi])).sum())
                if (orphan_impressions_user + orphan_impressions_item) > 0:
                    # sample rows with any orphan references
                    mask = pd.Series(False, index=imp.index)
                    if idu in present_cols and ds.users is not None:
                        mask = mask | (~imp[idu].isin(ds.users[idu]))
                    if idi in present_cols and ds.items is not None:
                        mask = mask | (~imp[idi].isin(ds.items[idi]))
                    orphan_impressions_samples = imp.loc[mask, present_cols].head(self.sample_rows)

        # ------ Duplicate interactions (u,i,t) ------
        duplicate_interactions = 0
        duplicate_interactions_samples = pd.DataFrame()
        ts_col = ds.schema.timestamp if ds.schema.timestamp in inter.columns else None
        if ts_col is not None:
            dup_mask = inter.duplicated([idu, idi, ts_col])
            duplicate_interactions = int(dup_mask.sum())
            if duplicate_interactions > 0:
                duplicate_interactions_samples = inter.loc[dup_mask, [idu, idi, ts_col]].head(self.sample_rows)
        else:
            # fallback: duplicated (u,i) if timestamp absent
            dup_mask = inter.duplicated([idu, idi])
            duplicate_interactions = int(dup_mask.sum())
            if duplicate_interactions > 0:
                duplicate_interactions_samples = inter.loc[dup_mask, [idu, idi]].head(self.sample_rows)

        # ------ Dtype-category mismatches for IDs ------
        dtype_mismatch_user = dtype_mismatch_item = False
        dtype_details = {}
        # collect dtype kinds for each table's id columns (when present)
        kinds_u = []
        kinds_i = []
        try:
            kinds_u.append(("interactions", _dtype_kind(inter[idu])))
        except Exception:
            pass
        if ds.users is not None:
            kinds_u.append(("users", _dtype_kind(ds.users[idu])))
        if ds.impressions is not None and idu in ds.impressions.columns:
            kinds_u.append(("impressions", _dtype_kind(ds.impressions[idu])))

        try:
            kinds_i.append(("interactions", _dtype_kind(inter[idi])))
        except Exception:
            pass
        if ds.items is not None:
            kinds_i.append(("items", _dtype_kind(ds.items[idi])))
        if ds.impressions is not None and idi in ds.impressions.columns:
            kinds_i.append(("impressions", _dtype_kind(ds.impressions[idi])))

        if kinds_u:
            dtype_details["user_id"] = kinds_u
            dtype_mismatch_user = len({k for _, k in kinds_u}) > 1
        if kinds_i:
            dtype_details["item_id"] = kinds_i
            dtype_mismatch_item = len({k for _, k in kinds_i}) > 1

        # ------ Status logic ------
        status = ResultStatus.PASS_
        reasons = []

        hard_fail = (
            (duplicate_user_ids > 0) or (duplicate_item_ids > 0) or
            (null_user_ids_users > 0) or (null_item_ids_items > 0) or
            (inter_null_user_ids > 0) or (inter_null_item_ids > 0) or
            (ds.users is not None and orphan_interactions_user > 0) or
            (ds.items is not None and orphan_interactions_item > 0) or
            (self.check_impressions and ds.impressions is not None and (orphan_impressions_user > 0 or orphan_impressions_item > 0))
        )
        if hard_fail:
            status = ResultStatus.FAIL
            reasons.append("duplicates/orphans/null_ids")

        if duplicate_interactions > 0:
            if self.fail_on_duplicate_interactions:
                status = ResultStatus.FAIL
                reasons.append("duplicate_interactions")
            elif self.warn_on_duplicate_interactions and status != ResultStatus.FAIL:
                status = ResultStatus.WARN
                reasons.append("duplicate_interactions")

        if dtype_mismatch_user or dtype_mismatch_item:
            if self.fail_on_dtype_mismatch:
                status = ResultStatus.FAIL
                reasons.append("dtype_mismatch")
            elif self.warn_on_dtype_mismatch and status != ResultStatus.FAIL:
                status = ResultStatus.WARN
                reasons.append("dtype_mismatch")

        summary = " | ".join(filter(None, [
            "OK" if status == ResultStatus.PASS_ else "Issues detected",
            "Reasons: " + ", ".join(reasons) if reasons else ""
        ]))

        metrics = {
            "duplicate_user_ids": int(duplicate_user_ids),
            "duplicate_item_ids": int(duplicate_item_ids),
            "users_null_user_id": int(null_user_ids_users),
            "items_null_item_id": int(null_item_ids_items),
            "interactions_null_user_id": int(inter_null_user_ids),
            "interactions_null_item_id": int(inter_null_item_ids),
            "orphan_interactions_user": int(orphan_interactions_user),
            "orphan_interactions_item": int(orphan_interactions_item),
            "orphan_impressions_user": int(orphan_impressions_user),
            "orphan_impressions_item": int(orphan_impressions_item),
            "duplicate_interactions": int(duplicate_interactions),
            "dtype_mismatch_user": bool(dtype_mismatch_user),
            "dtype_mismatch_item": bool(dtype_mismatch_item),
            "dtype_details": dtype_details,
        }

        tables: Dict[str, pd.DataFrame] = {}
        if not dup_user_values.empty:
            tables["duplicate_users"] = dup_user_values
        if not dup_item_values.empty:
            tables["duplicate_items"] = dup_item_values
        if not orphan_interactions_samples.empty:
            tables["orphan_interactions_samples"] = orphan_interactions_samples
        if not orphan_impressions_samples.empty:
            tables["orphan_impressions_samples"] = orphan_impressions_samples
        if not duplicate_interactions_samples.empty:
            tables["duplicate_interactions_samples"] = duplicate_interactions_samples

        return Result(self.name, status, summary, metrics=metrics, tables=tables)
