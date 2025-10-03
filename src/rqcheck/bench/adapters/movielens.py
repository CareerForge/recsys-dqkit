
from __future__ import annotations
from typing import Optional, Tuple
from pathlib import Path
import pandas as pd

def prepare(raw_dir: str, work_dir: str) -> Tuple[Optional[str], Optional[str], str, Optional[str]]:
    """
    Expect MovieLens 25M in raw_dir with files: ratings.csv, movies.csv
    Download from GroupLens and extract there.
    """
    raw = Path(raw_dir)
    ratings = raw / "ratings.csv"
    movies  = raw / "movies.csv"
    if not ratings.exists() or not movies.exists():
        raise SystemExit(f"Missing ratings.csv/movies.csv in {raw}. Place MovieLens 25M there.")
    # Load minimal columns
    r = pd.read_csv(ratings)
    m = pd.read_csv(movies)
    # Standardize
    interactions = pd.DataFrame({
        "user_id": r["userId"].astype("int64"),
        "item_id": r["movieId"].astype("int64"),
        "timestamp": pd.to_datetime(r["timestamp"], unit="s"),
        "event_type": "rating",
        "rating": r["rating"].astype(float)
    })
    # Time-based split: last 10% time as test
    cutoff = interactions["timestamp"].quantile(0.9)
    interactions["split"] = (interactions["timestamp"] >= cutoff).map({True:"test", False:"train"})
    items = pd.DataFrame({
        "item_id": m["movieId"].astype("int64"),
        "title": m["title"].astype(str),
        "genres": m["genres"].astype(str)
    })
    users = pd.DataFrame({"user_id": interactions["user_id"].unique()})
    # Write out
    w = Path(work_dir); w.mkdir(parents=True, exist_ok=True)
    up = w / "users.parquet"; ip = w / "items.parquet"; xp = w / "interactions.parquet"
    users.to_parquet(up); items.to_parquet(ip); interactions.to_parquet(xp)
    return str(up), str(ip), str(xp), None
