
# rqcheck — Data Quality for Recommender Systems (pandas-first)

`rqcheck` is a batteries-included toolkit to **profile and test RecSys datasets _before_ training**.  
It catches leaks, bias, drift, duplicates, exposure/logging issues, and more — then ships a clean **HTML scorecard** +
a **CI gate** you can drop into any pipeline.

> Focus: **pandas** dataframes. No Spark dependency. Works locally and in CI.

---

## Highlights

- **Deep library of recsys-specific checks**
  - Exact & near-duplicates (users/items, **embedding-based** content near-dups)
  - Train/val/test **leakage**
  - Negative-sampling diagnostics
  - **Popularity** & exposure **bias**
  - Exposure/logging health (propensities, positions, valid ranges)
  - Group **representativeness** & **imbalance/missingness**
  - **Cold-start** risk
  - Referential integrity across RS schema
  - Sessionization quality
  - Temporal **drift** & **seasonality**
  - Catalog health (**freshness & completeness**)
  - **Feedback-loop risk** (concentration, long-tail share, rank lock-in)
  - **IPS readiness** (propensity, ESS, clipping)
  - Cohort & **slice-aware** pre-train metric templates
  - **Identity stability** (ID reuse, alt-key collisions)
  - Behavioral test hooks (**RecList** integration ready)
  - Time-series **profiling & drift monitor** (JS/PSI)

- **One-file HTML scorecard** + CSV artifacts for tables
- **CLI + CI gate**: `exit 1` on FAIL/WARN per your policy
- **Composability**: run a preset suite or your custom list; **per-check overrides**
- **Scalable & deterministic**: sampling knobs + `random_state`
- **Docs & examples**: schema + notebook walkthrough

---

## Install

```bash
pip install -e .              # from this repo
# or add to your project, then:
python -m rqcheck --help
```

> Optional: `pyyaml` lets you pass a YAML `--config`. Without it, JSON config is supported.

---

## Quickstart (Python API)

```python
from rqcheck import RSDataset, Suite, generate_html_report, save_results_artifacts

# Load your dataframes
ds = RSDataset.from_frames(users_df, items_df, interactions_df, impressions_df=impressions_df)

# Choose preset + sampling + determinism
suite = Suite(suite="pretrain_default",
              cfg_overrides={"IPSReadinessCheck": {"ess_ratio_warn": 0.25}},
              row_sample=0.1, user_sample=0.2,
              time_range=("2025-01-01", "2025-03-01"),
              random_state=42)

# Run
results = suite.run(ds)

# Report & artifacts
generate_html_report(ds, results, "rqcheck_out/rqcheck_report.html", title="My RecSys Scorecard")
save_results_artifacts(results, "rqcheck_out")
```

> Need to pass **predictions** to the behavioral check? Either run it separately or re-run just that check and append its `Result` before report generation.

---

## CLI (end-to-end)

```bash
python -m rqcheck run \
  --dataset path:///path/to/dsdir \            # autodetect users/items/interactions/impressions.*
  --suite pretrain_default \
  --out ./rqcheck_out \
  --ci-gate \                                   # non-zero exit on failures
  --strict \                                    # treat WARN as gate failure (optional)
  --row-sample 0.1 --user-sample 0.2 \
  --time-start 2025-01-01 --time-end 2025-03-01 \
  --random-state 123
```

Or via config:

```yaml
# rqcheck.yaml
interactions: path:///data/recsys/interactions.parquet
users: path:///data/recsys/users.parquet
items: path:///data/recsys/items.parquet

suite: pretrain_default
overrides:
  ContentNearDuplicateCheck:
    similarity_threshold: 0.97
    max_items: 10000

out: ./rqcheck_out
title: "Recsys Data Quality Scorecard"
ci-gate: true
strict: false
random-state: 42

row-sample: 0.1
user-sample: 0.2
time-start: "2025-01-01"
time-end: "2025-03-01"
```

```bash
python -m rqcheck run --config rqcheck.yaml
```

---

## Checks at a glance

Each check returns a **normalized** `Result`:
- `status`, `name`, `summary`
- `metrics` (flat dict of key numbers)
- `artifacts`:
  - `tables`: name → DataFrame (also exported as CSV in `out/tables/`)
  - `figures`: optional lightweight plot specs
  - `samples`: name → sampled DataFrame rows
- `messages`: free-form notes or warnings
- `elapsed_ms`: runtime timing

See `src/rqcheck/checks/` for the full list. (Preset: `pretrain_default`.)

---

## Suites & overrides

```python
from rqcheck import Suite

suite = Suite(
  suite="pretrain_default",
  cfg_overrides={
    "PopularityBiasCheck": {"top_k": 100},
    "IPSReadinessCheck": {"ess_ratio_warn": 0.25, "ess_ratio_fail": 0.1},
  },
  row_sample=0.1, user_sample=0.2,
  time_range=("2025-01-01", "2025-02-15"),
  random_state=123,
)
results = suite.run(ds)
```

---

## Example notebook

See **`examples/01_quickstart.ipynb`** — we generate a synthetic RecSys dataset with:

- users (regions, age buckets),
- items (categories, brands, embeddings),
- interactions & impressions (with positions & propensities),
- predictions for behavioral tests.

Then we run the preset suite, generate the HTML report, and demonstrate how to run the **behavioral** check with predictions and combine results.

> After running the notebook, check `examples/out/rqcheck_report.html` + `examples/out/tables/*.csv`.

---

## Config schema

JSON Schema ships at `src/rqcheck/config/schema.json` for validators and editor tooling.

---

## Roadmap

- Spark & Arrow readers
- JUnit XML output for CI dashboards
- Inline charts (sparklines) in the HTML scorecard
- Sphinx/pdoc docs site with the notebook tutorial

---

## License

Apache-2.0 (or your choice). See `LICENSE`.


## Benchmarks (public datasets)

We ship light **adapters** for several popular datasets. Place the raw files under `benchmarks/data/<name>` and run:

```bash
# Example: MovieLens 25M
make bench-movielens

# Or directly via CLI
python -m rqcheck bench --name movielens25m \
  --raw-dir benchmarks/data/movielens25m \
  --work-dir benchmarks/work/{name} \
  --out benchmarks/out/{name} \
  --suite pretrain_default
```

Supported codes: `movielens25m`, `retailrocket`, `mind-small`, `kuairand`, `otto`, `amazon-reviews`.

Each run writes a scorecard HTML to `benchmarks/out/<name>/rqcheck_report.html` and CSV tables alongside it.
