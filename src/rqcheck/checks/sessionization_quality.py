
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
    # assume numeric seconds, convert to ns
    return (pd.to_numeric(s, errors="coerce") * 1_000_000_000).astype("Int64")

def _quantiles(arr: np.ndarray, qs=(0.0,0.1,0.25,0.5,0.75,0.9,0.99,1.0)) -> pd.DataFrame:
    if arr.size == 0:
        return pd.DataFrame({"quantile": list(qs), "value": [0]*len(qs)})
    vals = np.quantile(arr.astype(float), qs)
    return pd.DataFrame({"quantile": list(qs), "value": vals})

class SessionizationQualityCheck(Check):
    """
    Evaluate sessionization quality in interaction logs.

    Requirements:
      - interactions with user_id, timestamp, and a session_id column (from schema or override).

    What it measures:
      - Under-segmentation: sessions containing internal gaps larger than expected_max_gap.
      - Over-segmentation: consecutive sessions per user separated by a gap smaller than merge_gap.
      - Cross-user session_id reuse.
      - Overlapping sessions per user (time intervals overlap).
      - Session duration distribution; event-count per session distribution.
      - Sessions crossing splits (if split_col present).

    Status gating (defaults):
      - FAIL if cross-user reuse > 0 or overlapping sessions > 0.
      - FAIL/WARN if fraction_underseg >= underseg_fail/warn.
      - FAIL/WARN if fraction_overseg >= overseg_fail/warn.
      - FAIL if require_session_id=True and column missing.
    """
    name = "SessionizationQualityCheck"
    requires = ["interactions"]

    def __init__(
        self,
        session_id_col: Optional[str] = None,     # defaults to ds.schema.session_id
        expected_max_gap_minutes: float = 30.0,
        merge_gap_minutes: Optional[float] = None,  # if None, equals expected_max_gap_minutes
        expected_max_duration_hours: Optional[float] = 24.0,
        split_col: Optional[str] = "split",
        split_values: Optional[List[str]] = None,   # often ["train"]
        positive_event_types: Optional[List[str]] = None,
        require_session_id: bool = True,
        underseg_warn: float = 0.05,
        underseg_fail: float = 0.15,
        overseg_warn: float = 0.05,
        overseg_fail: float = 0.15,
        sample_rows: int = 200,
    ) -> None:
        self.session_id_col = session_id_col
        self.expected_max_gap_minutes = float(expected_max_gap_minutes)
        self.merge_gap_minutes = float(merge_gap_minutes) if merge_gap_minutes is not None else float(expected_max_gap_minutes)
        self.expected_max_duration_hours = None if expected_max_duration_hours is None else float(expected_max_duration_hours)
        self.split_col = split_col
        self.split_values = split_values or ["train"]
        self.positive_event_types = positive_event_types
        self.require_session_id = bool(require_session_id)
        self.underseg_warn = float(underseg_warn)
        self.underseg_fail = float(underseg_fail)
        self.overseg_warn = float(overseg_warn)
        self.overseg_fail = float(overseg_fail)
        self.sample_rows = int(sample_rows)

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
        idu, ts_col = ds.schema.user_id, ds.schema.timestamp
        ds.require_cols(inter, [idu, ts_col], "interactions")

        sess_col = self.session_id_col or ds.schema.session_id
        if sess_col is None or sess_col not in inter.columns:
            msg = f"Session column '{sess_col}' not found in interactions."
            if self.require_session_id:
                return Result(self.name, ResultStatus.FAIL, msg, metrics={"missing_session_col": True})
            else:
                return Result(self.name, ResultStatus.WARN, msg + " Skipping sessionization checks.", metrics={"missing_session_col": True})

        work = self._filter_interactions(inter, ds).copy()
        work["_ts"] = _to_int_ts(work[ts_col])

        # Basic per-session aggregates
        g = work.groupby([idu, sess_col])["_ts"]
        sess_stats = g.agg(["min","max","count"]).reset_index().rename(columns={"min":"start_ts","max":"end_ts","count":"events"})
        sess_stats["duration_ns"] = (sess_stats["end_ts"] - sess_stats["start_ts"]).astype("int64")
        n_sessions = int(sess_stats.shape[0])

        # Under-segmentation: internal gaps within session > expected_max_gap
        gap_ns = int(self.expected_max_gap_minutes * 60 * 1_000_000_000)
        diffs = work.sort_values([idu, sess_col, "_ts"]).groupby([idu, sess_col])["_ts"].diff().rename("diff")
        work["_diff"] = diffs
        underseg_sessions = work.groupby([idu, sess_col])["_diff"].max().reset_index()
        underseg_sessions["max_gap_ns"] = underseg_sessions["_diff"].fillna(0).astype("int64")
        underseg_sessions["underseg_flag"] = underseg_sessions["max_gap_ns"] > gap_ns
        n_underseg = int(underseg_sessions["underseg_flag"].sum())
        frac_underseg = float(n_underseg / max(1, n_sessions))

        underseg_examples = None
        if n_underseg > 0:
            viol_keys = underseg_sessions.loc[underseg_sessions["underseg_flag"], [idu, sess_col]].head(self.sample_rows)
            underseg_examples = work.merge(viol_keys, on=[idu, sess_col], how="inner").sort_values([idu, sess_col, "_ts"]).head(self.sample_rows)

        # Over-segmentation: consecutive sessions per user with gap < merge_gap
        merge_ns = int(self.merge_gap_minutes * 60 * 1_000_000_000)
        # Per user, sort sessions by start_ts, compute gap between previous end and next start
        per_user = sess_stats.sort_values([idu, "start_ts"]).groupby(idu)
        prev_end = per_user["end_ts"].shift(1)
        start = sess_stats.sort_values([idu, "start_ts"]).groupby(idu)["start_ts"].shift(0)
        user_sorted = sess_stats.sort_values([idu, "start_ts"]).copy()
        user_sorted["prev_end_ts"] = prev_end
        user_sorted["start_ts_sorted"] = start
        user_sorted["inter_session_gap_ns"] = (user_sorted["start_ts_sorted"] - user_sorted["prev_end_ts"]).astype("Int64")
        # flag only when there was a previous session (non-null) and gap_ns <= merge_ns
        user_sorted["overseg_flag"] = (user_sorted["prev_end_ts"].notna()) & (user_sorted["inter_session_gap_ns"].notna()) & (user_sorted["inter_session_gap_ns"] <= merge_ns)
        # transitions = number of (prev -> next) per user = sessions - users_with_sessions
        n_transitions = int((sess_stats.groupby(idu).size() - 1).clip(lower=0).sum())
        n_overseg = int(user_sorted["overseg_flag"].sum())
        frac_overseg = float(n_overseg / max(1, n_transitions))

        overseg_examples = None
        if n_overseg > 0:
            overseg_examples = user_sorted[user_sorted["overseg_flag"]].head(self.sample_rows)

        # Cross-user reuse of session_id
        # Count distinct users per session id (ignoring None)
        users_per_session = work.groupby(sess_col)[idu].nunique()
        cross_user_reuse = int((users_per_session > 1).sum())
        cross_user_examples = None
        if cross_user_reuse > 0:
            bad_sess = users_per_session[users_per_session > 1].index[: self.sample_rows]
            cross_user_examples = work[work[sess_col].isin(bad_sess)][[idu, sess_col, "_ts"]].sort_values([sess_col, "_ts"]).head(self.sample_rows)

        # Overlapping sessions per user
        overlaps = 0
        overlap_examples = None
        if n_sessions > 1:
            # For each user, check if intervals [start,end] overlap when sorted by start.
            def count_overlaps(df):
                df = df.sort_values("start_ts")
                end_prev = None
                c = 0
                for _, r in df.iterrows():
                    if end_prev is not None and r["start_ts"] <= end_prev:
                        c += 1
                    end_prev = max(end_prev, r["end_ts"]) if end_prev is not None else r["end_ts"]
                return c
            overlaps = int(sess_stats.groupby(idu).apply(count_overlaps).sum())
            if overlaps > 0:
                # sample overlapping sessions for first offending user
                for u, df in sess_stats.groupby(idu):
                    df = df.sort_values("start_ts")
                    end_prev = None
                    rows = []
                    for _, r in df.iterrows():
                        if end_prev is not None and r["start_ts"] <= end_prev:
                            rows.append(r)
                            break
                        end_prev = max(end_prev, r["end_ts"]) if end_prev is not None else r["end_ts"]
                    if rows:
                        overlap_examples = pd.DataFrame(rows).head(self.sample_rows)
                        break

        # Sessions crossing splits (if split provided)
        sessions_crossing_split = 0
        split_tbl = None
        if self.split_col and self.split_col in work.columns:
            sess_split_nu = work.groupby(sess_col)[self.split_col].nunique()
            sessions_crossing_split = int((sess_split_nu > 1).sum())
            if sessions_crossing_split > 0:
                bad_ids = sess_split_nu[sess_split_nu > 1].index[: self.sample_rows]
                split_tbl = work[work[sess_col].isin(bad_ids)][[idu, sess_col, self.split_col, "_ts"]].sort_values([sess_col, "_ts"]).head(self.sample_rows)

        # Duration & events distribution
        duration_tbl = _quantiles(sess_stats["duration_ns"].to_numpy())
        events_tbl = _quantiles(sess_stats["events"].to_numpy())

        # Long sessions
        long_sessions = 0
        long_sessions_tbl = None
        if self.expected_max_duration_hours is not None:
            max_dur_ns = int(self.expected_max_duration_hours * 3600 * 1_000_000_000)
            long_sessions_mask = sess_stats["duration_ns"] > max_dur_ns
            long_sessions = int(long_sessions_mask.sum())
            if long_sessions > 0:
                long_sessions_tbl = sess_stats[long_sessions_mask][[idu, sess_col, "duration_ns", "events"]].head(self.sample_rows)

        # Status gating
        status = ResultStatus.PASS_
        reasons: List[str] = []

        if cross_user_reuse > 0:
            status = ResultStatus.FAIL; reasons.append("cross_user_session_reuse>0")
        if overlaps > 0:
            status = ResultStatus.FAIL; reasons.append("overlapping_sessions>0")

        if frac_underseg >= self.underseg_fail:
            status = ResultStatus.FAIL; reasons.append("underseg>=fail")
        elif frac_underseg >= self.underseg_warn and status != ResultStatus.FAIL:
            status = ResultStatus.WARN; reasons.append("underseg>=warn")

        if n_transitions > 0:
            if frac_overseg >= self.overseg_fail:
                status = ResultStatus.FAIL; reasons.append("overseg>=fail")
            elif frac_overseg >= self.overseg_warn and status != ResultStatus.FAIL:
                status = ResultStatus.WARN; reasons.append("overseg>=warn")

        summary = (
            f"sessions={n_sessions}, underseg={frac_underseg:.1%} ({n_underseg}/{n_sessions}), "
            f"overseg={frac_overseg:.1%} ({n_overseg}/{max(1,n_transitions)} transitions), "
            f"cross_user_reuse={cross_user_reuse}, overlaps={overlaps}, crossing_split={sessions_crossing_split}. "
            + ("; ".join(reasons) if reasons else "OK")
        )

        metrics = {
            "sessions": n_sessions,
            "frac_underseg": round(frac_underseg, 6),
            "underseg_count": int(n_underseg),
            "frac_overseg": round(frac_overseg, 6),
            "overseg_count": int(n_overseg),
            "transitions": int(n_transitions),
            "cross_user_reuse": int(cross_user_reuse),
            "overlaps": int(overlaps),
            "sessions_crossing_split": int(sessions_crossing_split),
            "expected_max_gap_minutes": self.expected_max_gap_minutes,
            "merge_gap_minutes": self.merge_gap_minutes,
            "expected_max_duration_hours": self.expected_max_duration_hours,
        }

        tables = {
            "session_duration_quantiles": duration_tbl,
            "session_events_quantiles": events_tbl,
        }
        if underseg_examples is not None:
            tables["underseg_examples"] = underseg_examples
        if overseg_examples is not None:
            tables["overseg_examples"] = overseg_examples
        if cross_user_examples is not None:
            tables["cross_user_reuse_examples"] = cross_user_examples
        if overlap_examples is not None:
            tables["overlap_examples"] = overlap_examples
        if split_tbl is not None:
            tables["sessions_crossing_split_examples"] = split_tbl
        if long_sessions_tbl is not None:
            tables["long_sessions_examples"] = long_sessions_tbl

        return Result(self.name, status, summary, metrics=metrics, tables=tables)
