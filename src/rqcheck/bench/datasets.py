
from __future__ import annotations
from typing import Dict, Callable, Optional, Tuple
from pathlib import Path

from ..dataset import RSDataset, RSSchema
from .adapters.movielens import prepare as prepare_movielens
from .adapters.retailrocket import prepare as prepare_retailrocket
from .adapters.mind import prepare as prepare_mind_small
from .adapters.kuairand import prepare as prepare_kuairand
from .adapters.otto import prepare as prepare_otto
from .adapters.amazon_reviews import prepare as prepare_amazon

# Registry maps short codes to adapter callables
registry: Dict[str, Callable[..., Tuple[Optional[str], Optional[str], str, Optional[str]]]] = {
    "movielens25m": prepare_movielens,
    "retailrocket": prepare_retailrocket,
    "mind-small": prepare_mind_small,
    "kuairand": prepare_kuairand,
    "otto": prepare_otto,
    "amazon-reviews": prepare_amazon,
}

def prepare_dataset(name: str, raw_dir: str, work_dir: str) -> Tuple[Optional[str], Optional[str], str, Optional[str]]:
    """Return standardized file paths for the given dataset name.

    Returns (users_path, items_path, interactions_path, impressions_path).
    All paths point to CSV or Parquet files ready for rqcheck CLI.
    """
    if name not in registry:
        raise SystemExit(f"Unknown dataset '{name}'. Available: {', '.join(sorted(registry))}")
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    return registry[name](raw_dir=raw_dir, work_dir=work_dir)
