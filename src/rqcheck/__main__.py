
from __future__ import annotations
import argparse, sys, os, json
import pandas as pd

from .dataset import RSDataset, RSSchema
from .runner import discover_default_checks, run_checks, generate_html_report, compute_exit_code, save_results_artifacts
from .suite import Suite
from .logging_utils import get_logger

logger = get_logger("rqcheck.cli")

def _read(path: str) -> pd.DataFrame:
    if path is None: return None
    ext = os.path.splitext(path)[1].lower()
    if ext in (".csv", ".tsv"):
        sep = "," if ext == ".csv" else "\t"
        return pd.read_csv(path, sep=sep)
    elif ext in (".parquet", ".pq"):
        return pd.read_parquet(path)
    elif ext in (".json",):
        return pd.read_json(path, lines=path.endswith(".jsonl"))
    else:
        raise SystemExit(f"Unsupported file extension: {ext} for {path}")

def _maybe_yaml_load(path: str) -> dict:
    try:
        import yaml  # type: ignore
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except Exception as e:
        if path.endswith(".json"):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        raise SystemExit(f"Failed to read config '{path}'. Install pyyaml or provide JSON. Error: {e}")

def _find_in_dir(dir_path: str, base: str):
    for ext in (".parquet",".pq",".csv",".tsv",".json",".jsonl"):
        cand = os.path.join(dir_path, base + ext)
        if os.path.exists(cand):
            return cand
    return None


def _bench(argv):
    import argparse, os
    from .bench.datasets import prepare_dataset
    from .runner import generate_html_report, save_results_artifacts
    from .suite import Suite
    from .dataset import RSDataset, RSSchema
    import pandas as pd

    ap = argparse.ArgumentParser(prog="rqcheck bench", description="Run rqcheck on a registered benchmark dataset")
    ap.add_argument("--name", required=True, help="Dataset code: movielens25m|retailrocket|mind-small|kuairand|otto|amazon-reviews")
    ap.add_argument("--raw-dir", required=True, help="Directory where raw dataset files reside (already downloaded)")
    ap.add_argument("--work-dir", default="benchmarks/work/{name}", help="Where to write standardized parquet files")
    ap.add_argument("--out", default="benchmarks/out/{name}", help="Output directory for report & tables")
    ap.add_argument("--suite", default="pretrain_default", help="Suite preset to run")
    ap.add_argument("--title", default=None, help="Report title")
    ap.add_argument("--random-state", type=int, default=42)
    args = ap.parse_args(argv)

    work_dir = args.work_dir.format(name=args.name)
    out_dir = args.out.format(name=args.name)
    os.makedirs(work_dir, exist_ok=True); os.makedirs(out_dir, exist_ok=True)

    users, items, interactions, impressions = prepare_dataset(args.name, args.raw_dir, work_dir)

    def _read(path):
        if path is None: return None
        ext = os.path.splitext(path)[1].lower()
        if ext in (".csv",".tsv"):
            sep = "," if ext==".csv" else "\t"
            return pd.read_csv(path, sep=sep)
        elif ext in (".parquet",".pq"):
            return pd.read_parquet(path)
        elif ext in (".json",".jsonl"):
            return pd.read_json(path, lines=ext==".jsonl")
        else:
            raise SystemExit(f"Unsupported extension for {path}")

    users_df = _read(users); items_df = _read(items); inter_df = _read(interactions); impr_df = _read(impressions)

    schema = RSSchema(user_id="user_id", item_id="item_id", timestamp="timestamp", event_type="event_type")
    ds = RSDataset(users_df, items_df, inter_df, impressions_df=impr_df, schema=schema)

    suite = Suite(suite=args.suite, random_state=args.random_state)
    results = suite.run(ds)

    report_path = os.path.join(out_dir, "rqcheck_report.html")
    generate_html_report(ds, results, report_path, title=args.title or f"rqcheck • {args.name}")
    save_results_artifacts(results, out_dir)
    print(f"Benchmark complete for {args.name}. See {report_path}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="rqcheck", description="Recsys Data Quality Scorecard & CI Gate")
    ap.add_argument("command", nargs="?", default="run", help="Subcommand: run")
    ap.add_argument("--config", type=str, help="YAML/JSON configuration file")
    ap.add_argument("--dataset", type=str, help="Dataset base, e.g., path:///data/recsys")
    ap.add_argument("--users", type=str, help="Path to users file (csv/parquet/json)")
    ap.add_argument("--items", type=str, help="Path to items file")
    ap.add_argument("--interactions", type=str, help="Path to interactions file")
    ap.add_argument("--impressions", type=str, help="Path to impressions file (optional)")
    ap.add_argument("--user-id-col", type=str, default="user_id")
    ap.add_argument("--item-id-col", type=str, default="item_id")
    ap.add_argument("--timestamp-col", type=str, default="timestamp")
    ap.add_argument("--event-type-col", type=str, default="event_type")
    ap.add_argument("--suite", type=str, default=None, help="Preset suite name, e.g., pretrain_default")
    ap.add_argument("--out", type=str, default="rqcheck_out", help="Output directory")
    ap.add_argument("--title", type=str, default="Recsys Data Quality Scorecard")
    ap.add_argument("--strict", action="store_true", help="Treat WARN as failure (exit 1)")
    ap.add_argument("--fail-on", type=str, default=None, help="Comma-separated statuses to fail on (overrides --strict). E.g., 'FAIL,WARN'")
    ap.add_argument("--ignore", type=str, default="", help="Comma-separated check names to ignore for CI gate")
    ap.add_argument("--only", type=str, default="", help="Comma-separated list of check class names to run")
    ap.add_argument("--skip", type=str, default="", help="Comma-separated list of check class names to skip")
    ap.add_argument("--ci-gate", action="store_true", help="Enable CI exit code gating")
    # sampling/determinism
    ap.add_argument("--row-sample", type=float, default=None, help="Row sample fraction or count (float implies fraction)")
    ap.add_argument("--user-sample", type=float, default=None, help="User sample fraction or count (float implies fraction)")
    ap.add_argument("--time-start", type=str, default=None, help="Filter timestamps >= this (ISO)")
    ap.add_argument("--time-end", type=str, default=None, help="Filter timestamps <= this (ISO)")
    ap.add_argument("--random-state", type=int, default=None, help="Random seed for sampling/determinism")
    args = ap.parse_args(argv)

    if args.command != "run":
        raise SystemExit(f"Unknown command: {args.command}")

    cfg = {}
    if args.config:
        cfg = _maybe_yaml_load(args.config) or {}

    # Resolve paths from dataset base dir if provided
    users = args.users
    items = args.items
    interactions = args.interactions
    impressions = args.impressions
    if args.dataset and args.dataset.startswith("path://"):
        base = args.dataset.replace("path://", "", 1)
        users = users or _find_in_dir(base, "users")
        items = items or _find_in_dir(base, "items")
        interactions = interactions or _find_in_dir(base, "interactions")
        impressions = impressions or _find_in_dir(base, "impressions")

    # Allow config file to set/override anything not set by CLI
    def pick(*keys, default=None):
        for k in keys:
            if getattr(args, k.replace("-", "_"), None) not in (None, "", False):
                return getattr(args, k.replace("-", "_"))
            if k in cfg and cfg[k] not in (None, "", False):
                return cfg[k]
        return default

    users = users or cfg.get("users")
    items = items or cfg.get("items")
    interactions = interactions or cfg.get("interactions")
    impressions = impressions or cfg.get("impressions")

    if not interactions:
        raise SystemExit("Interactions file is required (via --interactions, config, or dataset path).")

    schema = RSSchema(
        user_id=pick("user-id-col") or "user_id",
        item_id=pick("item-id-col") or "item_id",
        timestamp=pick("timestamp-col") or "timestamp",
        event_type=pick("event-type-col") or "event_type"
    )

    users_df = _read(users) if users else None
    items_df = _read(items) if items else None
    inter_df = _read(interactions)
    impr_df = _read(impressions) if impressions else None
    ds = RSDataset(users=users_df, items=items_df, interactions=inter_df, impressions=impr_df, schema=schema)

    # Suite configuration
    suite_name = pick("suite")
    only = [s.strip() for s in pick("only", default="").split(",") if s.strip()]
    skip = {s.strip() for s in pick("skip", default="").split(",") if s.strip()}
    cfg_overrides = cfg.get("overrides", {})
    row_sample = pick("row-sample")
    user_sample = pick("user-sample")
    time_start = pick("time-start")
    time_end = pick("time-end")
    time_range = (time_start, time_end) if time_start or time_end else None
    random_state = pick("random-state")

    suite = Suite(
        checks=None,
        suite=suite_name,
        cfg_overrides=cfg_overrides,
        row_sample=row_sample,
        user_sample=user_sample,
        time_range=time_range,
        random_state=random_state,
    )

    checks = suite.checks
    if only:
        checks = [c for c in checks if c.__class__.__name__ in only]
    if skip:
        checks = [c for c in checks if c.__class__.__name__ not in skip]

    results = suite.run(ds)

    out_dir = pick("out") or args.out
    os.makedirs(out_dir, exist_ok=True)
    report_path = os.path.join(out_dir, "rqcheck_report.html")
    from .runner import generate_html_report
    generate_html_report(ds, results, report_path, title=pick("title") or args.title)
    save_results_artifacts(results, out_dir)

    gate = bool(pick("ci-gate") or args.ci_gate)
    ignore = [s.strip() for s in pick("ignore", default="").split(",") if s.strip()]
    code = compute_exit_code(results, strict=bool(pick("strict") or args.strict), fail_on=pick("fail-on"), ignore=ignore) if gate else 0
    print(f"Wrote report to {report_path}. Exit code={code}.")
    sys.exit(code)

if __name__ == "__main__":
    main()
