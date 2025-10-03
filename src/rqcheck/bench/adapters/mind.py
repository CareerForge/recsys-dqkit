
from __future__ import annotations
from typing import Optional, Tuple
from pathlib import Path
import pandas as pd

def _parse_impressions(s: str):
    # MIND behaviors: each impression is like "N123-0" separated by spaces; 1=clicked, 0=non-click
    pairs = []
    for tok in str(s).split():
        if "-" in tok:
            nid, lbl = tok.split("-")
            lbl = int(lbl)
            pairs.append((nid, lbl))
    return pairs

def prepare(raw_dir: str, work_dir: str) -> Tuple[Optional[str], Optional[str], str, Optional[str]]:
    """
    Expect MIND small in raw_dir with: behaviors.tsv, news.tsv
    """
    raw = Path(raw_dir)
    beh = None
    for name in ("behaviors.tsv", "behaviors_train.tsv"):
        p = raw / name
        if p.exists():
            beh = p; break
    news_path = raw / "news.tsv"
    if beh is None or not news_path.exists():
        raise SystemExit(f"Missing behaviors.tsv/news.tsv in {raw}.")

    b = pd.read_table(beh, header=None, names=["impression_id","user_id","time","history","impressions"])
    n = pd.read_table(news_path, header=None, names=["item_id","category","subcat","title","abstract","url","title_entities","abstract_entities"])

    # Expand impressions to long table
    rows = []
    for _, row in b.iterrows():
        ts = pd.to_datetime(row["time"])
        for nid, lbl in _parse_impressions(row["impressions"]):
            rows.append({"user_id": row["user_id"], "item_id": nid, "timestamp": ts, "clicked": int(lbl), "position": None})
    impressions = pd.DataFrame(rows)
    # Interactions = clicked only
    interactions = impressions[impressions["clicked"]==1].copy()
    interactions["event_type"] = "click"
    # Split by time (last 10% as test)
    cutoff = interactions["timestamp"].quantile(0.9) if not interactions.empty else pd.Timestamp.min
    interactions["split"] = (interactions["timestamp"] >= cutoff).map({True:"test", False:"train"})
    impressions["split"] = (impressions["timestamp"] >= cutoff).map({True:"test", False:"train"})
    # Items table (news)
    items = n[["item_id","category","subcat","title"]]
    users = pd.DataFrame({"user_id": b["user_id"].unique()})
    # Save
    w = Path(work_dir); w.mkdir(parents=True, exist_ok=True)
    up = w / "users.parquet"; ip = w / "items.parquet"; xp = w / "interactions.parquet"; mp = w / "impressions.parquet"
    users.to_parquet(up); items.to_parquet(ip); interactions.to_parquet(xp); impressions.to_parquet(mp)
    return str(up), str(ip), str(xp), str(mp)
