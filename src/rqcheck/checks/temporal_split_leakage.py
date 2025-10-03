
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from .base import Check, Result, ResultStatus
from ..dataset import RSDataset

def _to_int_ts(s: pd.Series) -> pd.Series:
    # Convert to int64 nanoseconds if datetime-like; otherwise ensure numeric
    if np.issubdtype(s.dtype, np.datetime64):
        return s.view('int64')
    # try to parse strings to datetime, else numeric
    if s.dtype == object:
        try:
            dt = pd.to_datetime(s, errors="raise", utc=False)
            return dt.view('int64')
        except Exception:
            pass
    # assume numeric
    try:
        return pd.to_numeric(s, errors="raise").astype("int64")
    except Exception as e:
        raise ValueError(f"Timestamp column must be datetime-like or numeric. Error: {e}")

def _split_order_index(value: str, order: Dict[str, int]) -> int:
    if value not in order:
        # unseen tokens get large index to be conservative
        return max(order.values()) + 1 if order else 0
    return order[value]

class TemporalSplitLeakageCheck(Check):
    """
    Detects temporal leakage across train/val/test splits for RS datasets.

    Modes:
      1) Explicit split column (e.g., 'split' with values 'train','val','test').
      2) Cutoff-based: derive split labels from timestamp cutoffs (val_start_ts, test_start_ts).
    """
    name = "TemporalSplitLeakageCheck"
    requires = ["interactions"]

    def __init__(
        self,
        split_col: Optional[str] = "split",
        split_order: Optional[Dict[str, int]] = None,
        val_start_ts: Optional[str] = None,
        test_start_ts: Optional[str] = None,
        session_id_col: Optional[str] = None,
        strict_sessions: bool = True,
    ) -> None:
        # default order
        self.split_col = split_col
        self.split_order = split_order or {"train": 0, "val": 1, "valid": 1, "validation": 1, "test": 2}
        self.val_start_ts = val_start_ts
        self.test_start_ts = test_start_ts
        self.session_id_col = session_id_col
        self.strict_sessions = strict_sessions

    def _derive_split_from_cutoffs(self, inter: pd.DataFrame, ts_col: str) -> pd.Series:
        if self.val_start_ts is None or self.test_start_ts is None:
            raise ValueError("Cutoff mode requires both val_start_ts and test_start_ts (parseable as datetime or numeric).")
        ts = _to_int_ts(inter[ts_col])
        # parse cutoffs
        def to_int(v):
            try:
                return pd.to_datetime(v).value
            except Exception:
                # numeric fallback (assume seconds)
                vnum = pd.to_numeric(pd.Series([v]), errors="raise").iloc[0]
                # interpret as seconds if small magnitude
                if abs(vnum) < 10_000_000_000:  # ~year 2286 in seconds
                    return int(vnum * 1_000_000_000)
                return int(vnum)
        val_cut = to_int(self.val_start_ts)
        test_cut = to_int(self.test_start_ts)
        labels = np.where(ts < val_cut, "train", np.where(ts < test_cut, "val", "test"))
        return pd.Series(labels, index=inter.index)

    def run(self, dataset: RSDataset, **kwargs) -> Result:
        ds = dataset
        inter = ds.interactions
        ds.require_cols(inter, [ds.schema.user_id, ds.schema.timestamp], "interactions")

        ts = _to_int_ts(inter[ds.schema.timestamp])

        # Determine split labels
        if self.split_col and self.split_col in inter.columns:
            split = inter[self.split_col].astype(str)
            split_source = "column"
        elif self.val_start_ts is not None and self.test_start_ts is not None:
            split = self._derive_split_from_cutoffs(inter, ds.schema.timestamp)
            split_source = "cutoffs"
        else:
            # No split info—perform only monotonicity check
            bad_users = (
                inter
                .sort_values([ds.schema.user_id, ds.schema.timestamp])
                .groupby(ds.schema.user_id)[ds.schema.timestamp]
                .apply(lambda s: (_to_int_ts(s).diff() < 0).any())
            )
            offenders = bad_users[bad_users].index.tolist()
            status = ResultStatus.WARN if len(offenders) == 0 else ResultStatus.FAIL
            summary = "No split info; performed per-user timestamp monotonicity check only."
            metrics = {"users_non_monotonic": len(offenders), "checked_mode": "monotonic_only"}
            return Result(self.name, status, summary, metrics=metrics)

        # Compose a working frame
        idu, idi = ds.schema.user_id, ds.schema.item_id
        cols = [idu, ds.schema.timestamp]
        if idi in inter.columns:
            cols.append(idi)
        work = inter[cols].copy()
        work["_ts"] = ts
        work["_split"] = split

        # 1) Per-user monotonicity (global)
        bad_users = (
            work.sort_values([idu, "_ts"]).groupby(idu)["_ts"]
            .apply(lambda s: (s.diff() < 0).any())
        )
        users_non_monotonic = int(bad_users.sum())

        # 2) Duplicate exact rows across different splits (same u,i,t but different split)
        dup_cross = 0
        if idi in work.columns:
            g = work.groupby([idu, idi, "_ts"])["_split"].nunique()
            dup_cross = int((g > 1).sum())

        # 3) (user,item) leakage: train occurs AFTER val/test
        leaky_pairs = 0
        leaky_table = None
        if idi in work.columns:
            agg = work.groupby([idu, idi, "_split"])["_ts"].min().reset_index()
            # pivot to get min ts per split
            piv = agg.pivot_table(index=[idu, idi], columns="_split", values="_ts", aggfunc="min")
            # For canonical names map 'valid'/'validation' to 'val' index using order indices
            # Compute min_ts for any split with order <= train and <= val etc via order ranks
            # To keep it simple: find train min ts; compare against any split with higher priority order index (val/test).
            # Identify which columns correspond to val-like and test-like per split_order ranks.
            order_map = {k: v for k, v in self.split_order.items()}
            # rename columns logically for checking
            train_cols = [c for c in piv.columns if order_map.get(str(c), 99) == min(order_map.values())]
            val_cols = [c for c in piv.columns if order_map.get(str(c), 99) == 1]
            test_cols = [c for c in piv.columns if order_map.get(str(c), 99) >= 2]
            # reduce to min across aliases
            def min_across(df, cols):
                if not cols:
                    return pd.Series(index=df.index, dtype="float64")
                return df[cols].min(axis=1)
            min_train = min_across(piv, train_cols)
            min_val = min_across(piv, val_cols)
            min_test = min_across(piv, test_cols)
            # leakage conditions: train exists AND (val exists and min_train > min_val) OR (test exists and min_train > min_test)
            mask = ((~min_train.isna()) & ((~min_val.isna()) & (min_train > min_val) | ((~min_test.isna()) & (min_train > min_test))))
            leaks_idx = piv.index[mask]
            leaky_pairs = int(mask.sum())
            if leaky_pairs > 0:
                leak_rows = []
                for (u,i) in leaks_idx:
                    leak_rows.append({
                        idu: u,
                        idi: i,
                        "train_min_ts": None if pd.isna(min_train.loc[(u,i)]) else int(min_train.loc[(u,i)]),
                        "val_min_ts": None if pd.isna(min_val.loc[(u,i)]) else int(min_val.loc[(u,i)]),
                        "test_min_ts": None if pd.isna(min_test.loc[(u,i)]) else int(min_test.loc[(u,i)]),
                    })
                leaky_table = pd.DataFrame(leak_rows).sort_values(["train_min_ts","val_min_ts","test_min_ts"], na_position="last")
        else:
            # If no item_id, do (user-only) leakage check
            agg = work.groupby([idu, "_split"])["_ts"].min().reset_index()
            piv = agg.pivot_table(index=[idu], columns="_split", values="_ts", aggfunc="min")
            order_map = {k: v for k, v in self.split_order.items()}
            train_cols = [c for c in piv.columns if order_map.get(str(c), 99) == min(order_map.values())]
            val_cols = [c for c in piv.columns if order_map.get(str(c), 99) == 1]
            test_cols = [c for c in piv.columns if order_map.get(str(c), 99) >= 2]
            def min_across(df, cols):
                if not cols:
                    return pd.Series(index=df.index, dtype="float64")
                return df[cols].min(axis=1)
            min_train = min_across(piv, train_cols)
            min_val = min_across(piv, val_cols)
            min_test = min_across(piv, test_cols)
            mask = ((~min_train.isna()) & ((~min_val.isna()) & (min_train > min_val) | ((~min_test.isna()) & (min_train > min_test))))
            leaks_idx = piv.index[mask]
            leaky_pairs = int(mask.sum())
            if leaky_pairs > 0:
                leaky_table = pd.DataFrame({idu: leaks_idx, "train_min_ts": min_train[mask], "val_min_ts": min_val[mask], "test_min_ts": min_test[mask]}).reset_index(drop=True)

        # 4) Sessions crossing splits
        sessions_crossing_split = 0
        session_tbl = None
        sess_col = self.session_id_col or ds.schema.session_id
        if sess_col and (sess_col in inter.columns):
            sess = inter[[sess_col]].copy()
            sess["_split"] = split
            g = sess.groupby(sess_col)["_split"].nunique()
            crossing_ids = g[g > 1].index.tolist()
            sessions_crossing_split = int(len(crossing_ids))
            if sessions_crossing_split > 0:
                session_tbl = inter.loc[inter[sess_col].isin(crossing_ids), [sess_col, ds.schema.timestamp, idu] + ([idi] if idi in inter.columns else []) + ([self.split_col] if (self.split_col and self.split_col in inter.columns) else [])].head(200)

        # 5) Users with split order violations (max ts in earlier split after min ts in later split)
        # More general per-user timeline sanity
        # Build per-user min/max per split order index and check monotonicity
        order_index = split.astype(str).map(lambda x: _split_order_index(x, self.split_order)).fillna(999).astype(int)
        work2 = work.copy()
        work2["_order"] = order_index
        user_minmax = work2.groupby([idu, "_order"])["_ts"].agg(["min","max"]).reset_index()
        # For each user, ensure that for k<j: max_k <= min_j
        def user_violation(df):
            df = df.sort_values("_order")
            prev_max = None
            for _, row in df.iterrows():
                if prev_max is None:
                    prev_max = row["max"]
                else:
                    if prev_max > row["min"]:
                        return True
                    prev_max = max(prev_max, row["max"])
            return False
        uv = user_minmax.groupby(idu).apply(user_violation)
        users_with_split_order_violations = int(uv.sum())

        # Status determination
        status = ResultStatus.PASS_
        reasons = []
        if leaky_pairs > 0:
            status = ResultStatus.FAIL; reasons.append("leaky_pairs>0")
        if sessions_crossing_split > 0 and self.strict_sessions:
            status = ResultStatus.FAIL; reasons.append("sessions_crossing_split>0")
        if dup_cross > 0:
            status = ResultStatus.FAIL; reasons.append("duplicate_rows_across_splits>0")
        if users_with_split_order_violations > 0 and status != ResultStatus.FAIL:
            status = ResultStatus.WARN; reasons.append("users_with_split_order_violations>0")
        if users_non_monotonic > 0 and status != ResultStatus.FAIL:
            status = ResultStatus.WARN; reasons.append("users_non_monotonic>0")

        summary = f"Mode={split_source}. Reasons: {', '.join(reasons) if reasons else 'none'}."

        metrics = {
            "mode": split_source,
            "users_non_monotonic": int(users_non_monotonic),
            "duplicate_rows_across_splits": int(dup_cross),
            "leaky_pairs": int(leaky_pairs),
            "sessions_crossing_split": int(sessions_crossing_split),
            "users_with_split_order_violations": int(users_with_split_order_violations),
        }
        tables = {}
        if leaky_table is not None:
            tables["leaky_pairs"] = leaky_table.head(200)
        if session_tbl is not None:
            tables["sessions_crossing_examples"] = session_tbl

        return Result(self.name, status, summary, metrics=metrics, tables=tables)
