
from __future__ import annotations
from typing import Optional, Tuple
from pathlib import Path
import pandas as pd

def prepare(raw_dir: str, work_dir: str) -> Tuple[Optional[str], Optional[str], str, Optional[str]]:
    """
    Expect an Amazon Reviews subset in raw_dir (e.g., Electronics.*)
    """
    raw = Path(raw_dir)
    # Try common filenames
    cand = None
    for name in ("Electronics.csv","reviews_Electronics_5.json","Electronics.json","electronics.parquet"):
        p = raw / name
        if p.exists():
            cand = p; break
    if cand is None:
        raise SystemExit(f"Place an Amazon Reviews subset in {raw}.")
    # Load
    if cand.suffix.lower() == ".parquet":
        df = pd.read_parquet(cand)
    elif cand.suffix.lower() == ".csv":
        df = pd.read_csv(cand)
    else:
        df = pd.read_json(cand, lines=True)
    # Canonicalize
    rename = {"reviewerID":"user_id", "asin":"item_id", "overall":"rating"}
    for k,v in list(rename.items()):
        if k in df.columns:
            df.rename(columns={k:v}, inplace=True)
    if "unixReviewTime" in df.columns:
        ts = pd.to_datetime(df["unixReviewTime"], unit="s")
    elif "reviewTime" in df.columns:
        ts = pd.to_datetime(df["reviewTime"], errors="coerce")
    else:
        ts = pd.to_datetime("1970-01-01")
    inter = pd.DataFrame({
        "user_id": df["user_id"].astype(str),
        "item_id": df["item_id"].astype(str),
        "timestamp": ts,
        "event_type": "rating",
        "rating": df.get("rating", None)
    })
    cutoff = inter["timestamp"].quantile(0.9) if not inter.empty else pd.Timestamp.min
    inter["split"] = (inter["timestamp"] >= cutoff).map({True:"test", False:"train"})
    # Items/users shells (metadata optional)
    items = pd.DataFrame({"item_id": inter["item_id"].unique()})
    users = pd.DataFrame({"user_id": inter["user_id"].unique()})
    w = Path(work_dir); w.mkdir(parents=True, exist_ok=True)
    up = w / "users.parquet"; ip = w / "items.parquet"; xp = w / "interactions.parquet"
    users.to_parquet(up); items.to_parquet(ip); inter.to_parquet(xp)
    return str(up), str(ip), str(xp), None
