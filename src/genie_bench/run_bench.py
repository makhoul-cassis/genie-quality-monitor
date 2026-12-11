# Databricks notebook source
# MAGIC %md
# MAGIC # Genie quality & drift bench
# MAGIC
# MAGIC Benches a curated Genie agent or Genie One against a frozen question bank:
# MAGIC
# MAGIC 1. Load the frozen question bank (`questions.yaml`, gold answers pinned in Git).
# MAGIC 2. Ask each question with no prior context, either to a **Genie agent** (Conversation API)
# MAGIC    or to **Genie One** (`system.ai.genie_one_mcp`).
# MAGIC 3. Trace every answer in MLflow and grade it with `mlflow.genai` judges against its gold answer.
# MAGIC 4. Render the report card, diff against the previous run of the same target (drift), and
# MAGIC    append the results to Delta for the dashboard and the regression alert.
# MAGIC
# MAGIC Drift is automatic: each run is compared with the last run of the same target.

# COMMAND ----------

import os
import sys

try:
    _ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()
    _here = "/Workspace" + os.path.dirname(_ctx.notebookPath().get())
except Exception:
    _here = os.getcwd()
if _here not in sys.path:
    sys.path.insert(0, _here)
print(f"module path: {_here}")

# COMMAND ----------

import hashlib
import json

import mlflow
from bank import load_bank
from databricks.sdk import WorkspaceClient
from drift import compare_runs
from genie_space_client import GenieSpaceClient
from report import render_bench_html
from run import run_bench
import persist

# COMMAND ----------

dbutils.widgets.dropdown(
    "provider", "genie_agent", ["genie_agent", "genie_one"], "Provider"
)
dbutils.widgets.text("space_id", "", "Genie space ID (genie_agent)")
dbutils.widgets.text(
    "space_title", "Pharmacy Operations", "Genie space title (used if no ID)"
)
dbutils.widgets.text(
    "space_variant", "baseline", "Space variant applied before this run"
)
dbutils.widgets.text(
    "experiment_name", "", "MLflow experiment (blank = ~/genie-quality-monitor)"
)
dbutils.widgets.text(
    "bank_path", "", "Question bank YAML (blank = questions.yaml beside this)"
)
dbutils.widgets.text("question_limit", "", "Question limit (blank = all)")
dbutils.widgets.text(
    "prev_run_id", "", "Previous run id (blank = latest run of the same target)"
)
dbutils.widgets.text("brand", "", "Report eyebrow label (blank = none)")
dbutils.widgets.text(
    "results_schema", "", "catalog.schema for Delta results (blank = skip)"
)

provider = dbutils.widgets.get("provider").strip()
space_id = dbutils.widgets.get("space_id").strip()
space_title = dbutils.widgets.get("space_title").strip()
space_variant = dbutils.widgets.get("space_variant").strip() or "baseline"
w = WorkspaceClient()
me = w.current_user.me().user_name
experiment_name = (
    dbutils.widgets.get("experiment_name").strip()
    or f"/Users/{me}/genie-quality-monitor"
)
bank_path = dbutils.widgets.get("bank_path").strip() or os.path.join(
    _here, "questions.yaml"
)
_raw_limit = dbutils.widgets.get("question_limit").strip()
question_limit = int(_raw_limit) if _raw_limit else None
prev_run_id = dbutils.widgets.get("prev_run_id").strip()
brand = dbutils.widgets.get("brand")
results_schema = dbutils.widgets.get("results_schema").strip()

if provider == "genie_agent" and not space_id:
    spaces = (
        w.api_client.do("GET", "/api/2.0/genie/spaces", query={"page_size": 100}).get(
            "spaces"
        )
        or []
    )
    hits = [s for s in spaces if (s.get("title") or "").strip() == space_title]
    if not hits:
        raise ValueError(
            f"No Genie space titled {space_title!r}; run apply_space_config first"
        )
    space_id = sorted(hits, key=lambda s: s.get("update_time") or "", reverse=True)[0][
        "space_id"
    ]
target = f"genie_agent:{space_id}" if provider == "genie_agent" else "genie_one"
print(
    f"provider={provider} target={target} variant={space_variant} experiment={experiment_name}"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run the bank

# COMMAND ----------

questions = load_bank(bank_path)
# A run is only comparable with runs of the same bank AND the same grader, so the drift key
# hashes both files: editing a gold answer or a scorer starts a new baseline.
bank_sha = hashlib.sha256(
    open(bank_path, "rb").read() + open(os.path.join(_here, "grading.py"), "rb").read()
).hexdigest()[:12]
print(f"Loaded {len(questions)} questions from {bank_path} (sha {bank_sha})")

if provider == "genie_agent":

    def genie_factory(workspace):
        return GenieSpaceClient(workspace, space_id, mlflow_module=mlflow)

else:
    from run import _default_genie_factory as genie_factory

summary = run_bench(
    questions,
    experiment_name=experiment_name,
    genie_factory=genie_factory,
    question_limit=question_limit,
    brand=brand,
)
run_id = summary["run_id"]
print(f"MLflow run: {summary['run_url']}")
print(f"Designations: {summary['designations']}  avg_score={summary['avg_score']}")
if summary.get("grading_error"):
    print(f"NOTE grading step did not score: {summary['grading_error']}")

client = mlflow.MlflowClient()
for key, value in {
    "bench_provider": provider,
    "bench_target": target,
    "space_id": space_id,
    "space_variant": space_variant,
    "bank_sha": bank_sha,
    "bench_question_count": str(summary["question_count"]),
}.items():
    client.set_tag(run_id, key, value)
compact = {
    k: summary[k]
    for k in (
        "run_id",
        "run_url",
        "experiment_id",
        "question_count",
        "designations",
        "avg_score",
        "questions_with_internal_sources",
        "per_question",
    )
}
compact.update(
    {
        "provider": provider,
        "target": target,
        "space_variant": space_variant,
        "bank_sha": bank_sha,
    }
)
client.log_dict(run_id, compact, "bench_summary.json")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Drift vs the previous run of the same target and bank

# COMMAND ----------

prev_summary = persist.previous_summary(
    client, summary["experiment_id"], target, bank_sha, run_id, prev_run_id
)
drift = compare_runs(prev_summary, compact) if prev_summary else None
if drift:
    print(
        f"Drift vs {drift['prev_run_id']}: good% delta {drift['designation_pct']['delta']['good']}, "
        f"regressions {[r['id'] for r in drift['regressions']]}, improvements {[r['id'] for r in drift['improvements']]}"
    )
    client.log_dict(run_id, drift, "bench_drift.json")
    client.set_tag(run_id, "bench_regressions", str(len(drift["regressions"])))
else:
    print("No previous run for this target and bank: this run is the baseline.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Report card

# COMMAND ----------

surface = (
    f"Genie agent {space_title or space_id}"
    if provider == "genie_agent"
    else "Genie One"
)
html = render_bench_html(
    summary["payload"],
    summary["reviews"],
    workspace_host=summary["workspace_host"],
    drift=drift,
    runtime_note=f"{surface} · space variant {space_variant} · bank {bank_sha} · experiment {experiment_name}",
    brand=brand,
)
if provider == "genie_agent":
    # The card names Genie One in its headline and scope by default; say which surface was graded.
    html = (
        html.replace(
            "<title>Genie One quality &amp; drift bench</title>",
            "<title>Genie agent quality &amp; drift bench</title>",
        )
        .replace(
            "<h1>Genie One quality &amp; drift bench</h1>",
            f"<h1>{surface}: quality &amp; drift bench</h1>",
        )
        .replace(
            "asked against Genie One,",
            f"asked against the {space_title or 'Genie'} agent,",
        )
        .replace(
            "<strong>Provider:</strong> Genie One via the shared MCP client;",
            "<strong>Provider:</strong> one Genie agent via the Genie Conversation API;",
        )
    )
client.log_text(run_id, html, "genie_bench_report.html")
displayHTML(html)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Append results to Delta (dashboard + alert)

# COMMAND ----------

if results_schema:
    persist.append_results(
        spark,
        results_schema,
        summary,
        compact,
        drift,
        provider=provider,
        target=target,
        space_id=space_id,
        space_variant=space_variant,
    )
    print(
        f"Appended run {run_id} to {results_schema}.genie_bench_runs / genie_bench_results"
    )

# COMMAND ----------

dbutils.notebook.exit(
    json.dumps(
        {
            "run_id": run_id,
            "run_url": summary["run_url"],
            "target": target,
            "designations": summary["designations"],
            "avg_score": summary["avg_score"],
            "regressions": [r["id"] for r in (drift or {}).get("regressions", [])],
            "grading_error": summary.get("grading_error", ""),
        }
    )
)
