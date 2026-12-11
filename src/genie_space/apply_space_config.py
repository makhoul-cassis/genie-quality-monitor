# Databricks notebook source
# MAGIC %md
# MAGIC # Apply the Genie agent config from YAML (space as code)
# MAGIC
# MAGIC Find the space by title; create it if missing, otherwise replace its serialized config
# MAGIC with the YAML. No space IDs
# MAGIC are stored anywhere. The space ID is published as a task value for the bench task.

# COMMAND ----------

import hashlib
import json

import yaml
from databricks.sdk import WorkspaceClient

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "genie_monitoring_demo")
dbutils.widgets.text("warehouse_id", "")
dbutils.widgets.text("space_title", "Pharmacy Operations")
dbutils.widgets.text("space_variant", "baseline")
dbutils.widgets.text("config_path", "")
dbutils.widgets.text(
    "share_with_group", "", "Group to grant CAN_RUN (blank = owner only)"
)

CATALOG = dbutils.widgets.get("catalog").strip()
SCHEMA = dbutils.widgets.get("schema").strip()
WAREHOUSE_ID = dbutils.widgets.get("warehouse_id").strip()
TITLE = dbutils.widgets.get("space_title").strip()
VARIANT = (dbutils.widgets.get("space_variant") or "baseline").strip().lower()
CONFIG_PATH = dbutils.widgets.get("config_path").strip()
SHARE_GROUP = dbutils.widgets.get("share_with_group").strip()
if not (TITLE and WAREHOUSE_ID and CONFIG_PATH):
    raise ValueError("space_title, warehouse_id and config_path are required")

w = WorkspaceClient()

# COMMAND ----------


def _expand(obj):
    if isinstance(obj, str):
        return obj.replace("${catalog}", CATALOG).replace("${schema}", SCHEMA)
    if isinstance(obj, list):
        return [_expand(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _expand(v) for k, v in obj.items()}
    return obj


def _gen_id(seed: str) -> str:
    """32-char lowercase hex ID, stable per seed (so re-applying the YAML is idempotent)."""
    return hashlib.sha256(seed.encode()).hexdigest()[:32]


config = _expand(yaml.safe_load(open(CONFIG_PATH)))
if VARIANT not in config["variants"]:
    raise ValueError(
        f"Unknown space_variant {VARIANT!r}; expected one of {sorted(config['variants'])}"
    )
variant = config["variants"][VARIANT]


def _sources(entries):
    out = []
    for entry in entries or []:
        row = {"identifier": entry["identifier"]}
        if variant.get("column_configs"):
            row["column_configs"] = sorted(
                variant["column_configs"], key=lambda c: c["column_name"]
            )
        out.append(row)
    return sorted(out, key=lambda r: r["identifier"])


space = {"version": 2, "config": {}, "data_sources": {}, "instructions": {}}
if variant.get("tables"):
    space["data_sources"]["tables"] = _sources(variant["tables"])
if variant.get("metric_views"):
    space["data_sources"]["metric_views"] = _sources(variant["metric_views"])
if variant.get("sample_questions"):
    space["config"]["sample_questions"] = sorted(
        [
            {"id": _gen_id(f"sample:{q}"), "question": [q]}
            for q in variant["sample_questions"]
        ],
        key=lambda x: x["id"],
    )
text = (variant.get("instructions") or "").strip()
if text:
    paragraphs = [p.strip() + "\n" for p in text.split("\n\n") if p.strip()]
    space["instructions"]["text_instructions"] = [
        {"id": _gen_id("text_instructions"), "content": paragraphs}
    ]
examples = []
for item in variant.get("example_sqls") or []:
    examples.append(
        {
            "id": _gen_id(f"example:{item['question']}"),
            "question": [item["question"]],
            "sql": [line + "\n" for line in item["sql"].split("\n")],
        }
    )
if examples:
    space["instructions"]["example_question_sqls"] = sorted(
        examples, key=lambda x: x["id"]
    )
serialized = json.dumps(space)
print(
    f"variant={VARIANT}: {len(space['data_sources'].get('tables', []))} tables, "
    f"{len(space['data_sources'].get('metric_views', []))} metric views, "
    f"{len(examples)} example SQL, instructions={'yes' if text else 'no'}"
)

# COMMAND ----------


def _list_spaces():
    out, token = [], None
    while True:
        query = {"page_size": 100}
        if token:
            query["page_token"] = token
        resp = w.api_client.do("GET", "/api/2.0/genie/spaces", query=query)
        out.extend(resp.get("spaces") or [])
        token = resp.get("next_page_token")
        if not token:
            return out


me = w.current_user.me().user_name
matches = [s for s in _list_spaces() if (s.get("title") or "").strip() == TITLE]
description = (config.get("description") or "").strip()
if not matches:
    created = w.api_client.do(
        "POST",
        "/api/2.0/genie/spaces",
        body={
            "title": TITLE,
            "warehouse_id": WAREHOUSE_ID,
            "serialized_space": serialized,
            "description": description,
        },
    )
    space_id = created.get("space_id") or created.get("id")
    print(f"Created Genie space {TITLE!r}: {space_id}")
else:
    if len(matches) > 1:
        print(
            f"WARNING: {len(matches)} spaces titled {TITLE!r}; updating the most recently updated one"
        )
    target = sorted(matches, key=lambda s: s.get("update_time") or "", reverse=True)[0]
    space_id = target["space_id"]
    w.api_client.do(
        "PATCH",
        f"/api/2.0/genie/spaces/{space_id}",
        body={
            "title": TITLE,
            "warehouse_id": WAREHOUSE_ID,
            "serialized_space": serialized,
            "description": description,
        },
    )
    print(f"Updated Genie space {TITLE!r}: {space_id} -> variant {VARIANT}")

if SHARE_GROUP:
    w.api_client.do(
        "PATCH",
        f"/api/2.0/permissions/genie/{space_id}",
        body={
            "access_control_list": [
                {"group_name": SHARE_GROUP, "permission_level": "CAN_RUN"}
            ],
        },
    )
    print(
        f"Granted CAN_RUN on the space to {SHARE_GROUP!r} (they still need SELECT on the sources)"
    )

# Read it back so the run log shows exactly what Genie will use.
applied = w.api_client.do(
    "GET",
    f"/api/2.0/genie/spaces/{space_id}",
    query={"include_serialized_space": "true"},
)
applied_space = json.loads(applied.get("serialized_space") or "{}")
print(json.dumps({k: applied_space.get(k) for k in ("data_sources",)}, indent=1)[:1500])
host = w.config.host.rstrip("/")
print(f"Space URL: {host}/genie/rooms/{space_id}?o={w.get_workspace_id()}")
dbutils.jobs.taskValues.set(key="space_id", value=space_id)
dbutils.jobs.taskValues.set(key="space_variant", value=VARIANT)
