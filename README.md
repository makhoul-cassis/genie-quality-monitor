# Genie quality and drift monitor

A daily check of Genie's answers on a synthetic pharmacy operations dataset. A job applies a Genie agent's config from YAML, asks a fixed bank of questions, and grades every answer against a gold answer with MLflow. It then compares the ratings with the previous run, so a bad change to the agent shows up as a regression and a SQL alert fires.

Every record is synthetic: generated pharmacies, prescription fills and prices. There are no real patients, pharmacies or prices.

## What it deploys

- Synthetic `pharmacies` and `fills` tables, a `fill_metrics` metric view, and Delta tables of bench results (`genie_bench_runs`, `genie_bench_results`).
- The `Pharmacy Operations` Genie agent, built from `src/genie_space/pharmacy_ops_space.yaml`. It has a `baseline` variant and a deliberately broken `degraded` one.
- A daily job at 07:00 ET: apply the config, bench the agent, then bench Genie One on the same questions.
- One MLflow run per bench run, with a trace per answer and a report card artifact (`genie_bench_report.html`).
- A "Genie quality monitor" dashboard, plus an alert at 08:00 ET that fires on any regression or when fewer than 80% of answers are Good.

## Requirements

- A Databricks workspace with Unity Catalog, serverless jobs, Genie and a SQL warehouse.
- Permission to create a schema in the catalog you choose. The Genie One bench also needs access to the Genie One MCP server (`system.ai.genie_one_mcp`).
- The Databricks CLI, with a profile for that workspace.

## Run it

Set the two required bundle variables, then deploy and run:

```bash
export BUNDLE_VAR_catalog=<catalog>
export BUNDLE_VAR_warehouse_id=<sql-warehouse-id>

databricks bundle deploy --profile <profile>
databricks bundle run setup_demo_data --profile <profile>        # once
databricks bundle run genie_quality_monitor --profile <profile> --params space_variant=degraded,include_genie_one=false
databricks bundle run genie_quality_monitor --profile <profile> --params space_variant=baseline,include_genie_one=false
```

- **Agent only:** `include_genie_one=false` grades just the Genie agent, which takes about 4 minutes.
- **Breaking it on purpose:** the `degraded` variant swaps the metric view for the raw tables and drops the instructions, and the report card lists the regressions. Rerun with `baseline` to recover.
- **Schedules:** the daily job and the alert deploy paused. Set `BUNDLE_VAR_schedule_pause_status=UNPAUSED` before deploying to run them every day.

## How it works

```
questions.yaml ──► load_bank() ──► ask the Genie agent or Genie One
                                          │
                          MLflow trace per answer, gold answer as the expectation
                                          │
               mlflow.genai.evaluate: Correctness, Guidelines, numeric code check
                                          │
                good / acceptable / needs improvement ──► report card
                                          │
                 compare with the previous run ──► Delta tables, dashboard, alert
```

- **The bank:** each question in `src/genie_bench/questions.yaml` has an `id`, a `category` (KPI, BREAKDOWN, RANKING, DEFINITION, AMBIGUOUS), a `grade_on` mode (`numeric`, `exact`, `semantic` or `should_clarify`), a `gold_answer`, and optional `notes` and `gold_sql`.
- **Ratings:** a score of 0.75 or more is good, 0.4 or more is acceptable, and anything lower needs improvement. A `should_clarify` question is good only when Genie asks a clarifying question instead of answering.
- **Drift:** each run is compared with the last run of the same target and the same drift key. The key hashes `questions.yaml` and `grading.py`, so editing either one starts a new baseline.
- **"Internal data observed":** the report flags answers whose captured metadata shows private sources. These are SQL run in the evaluation workspace, links into the workspace, and any host you add to `_PRIVATE_HOSTS` in `src/genie_bench/genie_client.py`.

## Writing gold answers

Put only the facts a correct answer must contain in `gold_answer`. The Correctness judge fails an answer that leaves any of them out, so extra context goes in `notes`, which the grader ignores.

Numeric questions are checked in code instead: every figure must be within 0.5% of the gold answer. The judge alone failed "91.56%" against a gold answer of "91.6%".

## Tests

```bash
PYTHONPATH=src/genie_bench uv run --no-project --python 3.12 \
  --with pyyaml --with "mistune>=3,<4" --with mlflow-skinny --with databricks-sdk --with pytest \
  python -m pytest -q src/genie_bench/tests
```

The tests drive the whole flow with fakes, so they need no workspace or credentials.

## License and support

© 2026 Databricks, Inc. All rights reserved. The source in this project is provided subject to the [Databricks License](https://databricks.com/db-license-source); see `LICENSE.md` and `NOTICE.md`.

It's provided as-is for learning and exploration. It isn't an official Databricks product, and Databricks Support doesn't cover it.
