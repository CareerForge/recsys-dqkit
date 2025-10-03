
from __future__ import annotations
import argparse, os, pandas as pd
from .dataset import RSDataset
from .suite import Suite
from .checks import (
    ReferentialIntegrityCheck,
    TemporalSplitLeakageCheck,
    DuplicateEntityCheck,
    PopularitySkewCheck,
)

def build_default_suite():
    return Suite([
        ReferentialIntegrityCheck(),
        TemporalSplitLeakageCheck(),
        DuplicateEntityCheck(entity="items"),
        PopularitySkewCheck(),
    ])

def main():
    ap = argparse.ArgumentParser("rqcheck")
    sub = ap.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="Run default suite on csv inputs")
    run.add_argument("--users", default=None, help="Path to users.csv")
    run.add_argument("--items", default=None, help="Path to items.csv")
    run.add_argument("--interactions", required=True, help="Path to interactions.csv")
    run.add_argument("--impressions", default=None, help="Path to impressions.csv")
    run.add_argument("--out", default="artifacts", help="Output dir")
    run.add_argument("--reporter", choices=["html", "json"], default="html")

    args = ap.parse_args()
    users = pd.read_csv(args.users) if args.users else None
    items = pd.read_csv(args.items) if args.items else None
    interactions = pd.read_csv(args.interactions)
    impressions = pd.read_csv(args.impressions) if args.impressions else None

    ds = RSDataset.from_frames(users, items, interactions, impressions)
    suite = build_default_suite()
    run_out = suite.run(ds, reporter=args.reporter, out_dir=args.out, ci_gate=False)
    print(f"Report written to: {args.out}")
    if run_out["exit_code"] != 0:
        raise SystemExit(run_out["exit_code"])
