"""Generate src/dashboard/genie_quality_monitor.lvdash.json (AI/BI dashboard, bare table names).

Run: python3 scripts/build_dashboard.py. Datasets read the bench's Delta tables
(genie_bench_runs, genie_bench_results) plus system.query.history / system.access.audit for the
spaces the bench has graded, so the page shows quality next to real usage.
"""

import json
import os

# Drift is only meaningful on one frozen bank, so every dataset reads runs of the current bank.
CURRENT_BANK = (
    "bank_sha = (SELECT bank_sha FROM genie_bench_runs ORDER BY run_ts DESC LIMIT 1)"
)
SURFACE = "CASE WHEN provider = 'genie_agent' THEN 'Genie agent' ELSE 'Genie One' END"
RATING = (
    "CASE designation WHEN 'good' THEN 'Good' WHEN 'needs_input' THEN 'Acceptable' "
    "WHEN 'bad' THEN 'Needs improvement' ELSE 'Ungraded' END"
)


def ds(name, display, sql):
    lines = [line + "\n" for line in sql.strip().split("\n")]
    return {"name": name, "displayName": display, "queryLines": lines}


DATASETS = [
    ds(
        "ds_runs",
        "Bench runs",
        f"""
SELECT run_ts, {SURFACE} AS surface, space_variant, questions, good, acceptable, needs_improvement,
  good_pct / 100.0 AS good_rate, avg_score, coalesce(regressions, 0) AS regressions,
  coalesce(improvements, 0) AS improvements, prev_run_id, run_id, run_url, bank_sha
FROM genie_bench_runs
WHERE {CURRENT_BANK}
ORDER BY run_ts""",
    ),
    ds(
        "ds_latest_agent",
        "Latest Genie agent run",
        f"""
SELECT good_pct / 100.0 AS good_rate, avg_score, coalesce(regressions, 0) AS regressions, questions,
  space_variant, run_ts
FROM genie_bench_runs
WHERE provider = 'genie_agent' AND {CURRENT_BANK}
QUALIFY row_number() OVER (ORDER BY run_ts DESC) = 1""",
    ),
    ds(
        "ds_latest_one",
        "Latest Genie One run",
        f"""
SELECT good_pct / 100.0 AS good_rate, avg_score, questions, run_ts
FROM genie_bench_runs
WHERE provider = 'genie_one' AND {CURRENT_BANK}
QUALIFY row_number() OVER (ORDER BY run_ts DESC) = 1""",
    ),
    ds(
        "ds_latest_results",
        "Latest answers per question",
        f"""
WITH latest AS (
  SELECT provider, max(run_ts) AS run_ts FROM genie_bench_runs WHERE {CURRENT_BANK} GROUP BY provider
)
SELECT {SURFACE.replace("provider", "r.provider")} AS surface, r.question_id, r.category, {RATING.replace("designation", "r.designation")} AS rating, r.score,
  CASE r.prev_designation WHEN 'good' THEN 'Good' WHEN 'needs_input' THEN 'Acceptable'
    WHEN 'bad' THEN 'Needs improvement' ELSE NULL END AS previous_rating,
  CASE WHEN r.regressed THEN 'Regressed' ELSE '' END AS change, r.question, r.gold_answer,
  r.genie_answer, r.space_variant, r.run_ts
FROM genie_bench_results r JOIN latest l ON r.provider = l.provider AND r.run_ts = l.run_ts
ORDER BY surface, r.regressed DESC, r.score ASC NULLS FIRST""",
    ),
    ds(
        "ds_ratings_by_category",
        "Latest ratings by category",
        f"""
WITH latest AS (
  SELECT provider, max(run_ts) AS run_ts FROM genie_bench_runs WHERE {CURRENT_BANK} GROUP BY provider
)
SELECT {SURFACE.replace("provider", "r.provider")} AS surface, r.category, {RATING.replace("designation", "r.designation")} AS rating, count(*) AS answers
FROM genie_bench_results r JOIN latest l ON r.provider = l.provider AND r.run_ts = l.run_ts
GROUP BY ALL""",
    ),
    ds(
        "ds_genie_queries",
        "SQL Genie ran on graded spaces (system.query.history)",
        """
SELECT DATE_TRUNC('HOUR', start_time) AS hour, execution_status,
  count(*) AS statements, avg(total_duration_ms) / 1000.0 AS avg_seconds
FROM system.query.history
WHERE query_source.genie_space_id IN (SELECT DISTINCT space_id FROM genie_bench_runs WHERE space_id IS NOT NULL)
  AND start_time >= current_timestamp() - INTERVAL 14 DAYS
GROUP BY ALL
ORDER BY hour""",
    ),
    ds(
        "ds_genie_audit",
        "Genie agent events (system.access.audit)",
        """
SELECT DATE_TRUNC('HOUR', event_time) AS hour, action_name, count(*) AS events
FROM system.access.audit
WHERE service_name = 'aibiGenie'
  AND event_date >= current_date() - 14
  AND request_params['space_id'] IN (SELECT DISTINCT space_id FROM genie_bench_runs WHERE space_id IS NOT NULL)
GROUP BY ALL
ORDER BY hour""",
    ),
]

PCT = {"type": "number-percent", "decimalPlaces": {"type": "max", "places": 1}}


def text(name, lines, x, y, w, h):
    return {
        "widget": {"name": name, "multilineTextboxSpec": {"lines": lines}},
        "position": {"x": x, "y": y, "width": w, "height": h},
    }


def counter(name, dataset, field, title, desc, fmt, x, y, w=3, h=3):
    enc = {"fieldName": field, "displayName": title}
    if fmt:
        enc["format"] = fmt
    return {
        "widget": {
            "name": name,
            "queries": [
                {
                    "name": "main_query",
                    "query": {
                        "datasetName": dataset,
                        "fields": [{"name": field, "expression": f"`{field}`"}],
                        "disaggregated": True,
                    },
                }
            ],
            "spec": {
                "version": 2,
                "widgetType": "counter",
                "encodings": {"value": enc},
                "frame": {
                    "showTitle": True,
                    "title": title,
                    "showDescription": True,
                    "description": desc,
                },
            },
        },
        "position": {"x": x, "y": y, "width": w, "height": h},
    }


def table(name, dataset, cols, title, desc, x, y, w, h):
    return {
        "widget": {
            "name": name,
            "queries": [
                {
                    "name": "main_query",
                    "query": {
                        "datasetName": dataset,
                        "fields": [
                            {"name": c[0], "expression": f"`{c[0]}`"} for c in cols
                        ],
                        "disaggregated": True,
                    },
                }
            ],
            "spec": {
                "version": 2,
                "widgetType": "table",
                "encodings": {
                    "columns": [
                        dict(
                            {"fieldName": c[0], "displayName": c[1]},
                            **(c[2] if len(c) > 2 else {}),
                        )
                        for c in cols
                    ]
                },
                "frame": {
                    "showTitle": True,
                    "title": title,
                    "showDescription": True,
                    "description": desc,
                },
            },
        },
        "position": {"x": x, "y": y, "width": w, "height": h},
    }


RATING_COLORS = [
    {"value": "Good", "color": "#2FA37A"},
    {"value": "Acceptable", "color": "#E3B34C"},
    {"value": "Needs improvement", "color": "#E8543E"},
    {"value": "Ungraded", "color": "#9AA8AE"},
]

quality = [
    text(
        "title",
        [
            "## Genie quality monitor\n",
            "\n",
            "A frozen question bank, asked every morning and graded against gold answers by MLflow judges. "
            "A good answer that slips in a later run is a regression. Report cards live on each MLflow run.",
        ],
        0,
        0,
        12,
        2,
    ),
    counter(
        "kpi_agent_good",
        "ds_latest_agent",
        "good_rate",
        "Good answers, Genie agent",
        "Latest run · score ≥ 0.75, or a clarifying question when one was due",
        PCT,
        0,
        2,
    ),
    counter(
        "kpi_agent_score",
        "ds_latest_agent",
        "avg_score",
        "Average correctness, Genie agent",
        "Latest run · mean judge score, 0 to 1",
        {"type": "number-plain", "decimalPlaces": {"type": "exact", "places": 2}},
        3,
        2,
    ),
    counter(
        "kpi_agent_regressions",
        "ds_latest_agent",
        "regressions",
        "Regressions vs previous run",
        "Latest Genie agent run · alert fires above 0",
        None,
        6,
        2,
    ),
    counter(
        "kpi_one_good",
        "ds_latest_one",
        "good_rate",
        "Good answers, Genie One",
        "Latest run · same bank, no curated context",
        PCT,
        9,
        2,
    ),
    {
        "widget": {
            "name": "trend_good",
            "queries": [
                {
                    "name": "main_query",
                    "query": {
                        "datasetName": "ds_runs",
                        "fields": [
                            {"name": "run_ts", "expression": "`run_ts`"},
                            {"name": "good_rate", "expression": "`good_rate`"},
                            {"name": "surface", "expression": "`surface`"},
                        ],
                        "disaggregated": True,
                    },
                }
            ],
            "spec": {
                "version": 3,
                "widgetType": "line",
                "encodings": {
                    "x": {
                        "fieldName": "run_ts",
                        "scale": {"type": "temporal"},
                        "displayName": "Run",
                    },
                    "y": {
                        "fieldName": "good_rate",
                        "scale": {"type": "quantitative"},
                        "displayName": "Good answers",
                        "format": PCT,
                    },
                    "color": {
                        "fieldName": "surface",
                        "scale": {
                            "type": "categorical",
                            "mappings": [
                                {"value": "Genie agent", "color": "#FF3621"},
                                {"value": "Genie One", "color": "#2272B4"},
                            ],
                        },
                        "displayName": "Surface",
                    },
                },
                "frame": {
                    "showTitle": True,
                    "title": "Good answers per run",
                    "showDescription": True,
                    "description": "Drift shows up as a drop on the same frozen bank",
                },
            },
        },
        "position": {"x": 0, "y": 5, "width": 8, "height": 6},
    },
    {
        "widget": {
            "name": "ratings_by_category",
            "queries": [
                {
                    "name": "main_query",
                    "query": {
                        "datasetName": "ds_ratings_by_category",
                        "fields": [
                            {"name": "category", "expression": "`category`"},
                            {"name": "sum(answers)", "expression": "SUM(`answers`)"},
                            {"name": "rating", "expression": "`rating`"},
                        ],
                        "disaggregated": False,
                    },
                }
            ],
            "spec": {
                "version": 3,
                "widgetType": "bar",
                "encodings": {
                    "x": {
                        "fieldName": "sum(answers)",
                        "scale": {"type": "quantitative"},
                        "displayName": "Answers",
                    },
                    "y": {
                        "fieldName": "category",
                        "scale": {"type": "categorical"},
                        "displayName": "Category",
                    },
                    "color": {
                        "fieldName": "rating",
                        "scale": {"type": "categorical", "mappings": RATING_COLORS},
                        "displayName": "Rating",
                    },
                },
                "frame": {
                    "showTitle": True,
                    "title": "Latest ratings by question type",
                    "showDescription": True,
                    "description": "Both surfaces, latest run each",
                },
            },
        },
        "position": {"x": 8, "y": 5, "width": 4, "height": 6},
    },
    table(
        "latest_answers",
        "ds_latest_results",
        [
            ("surface", "Surface"),
            ("question_id", "Question ID"),
            ("category", "Type"),
            ("rating", "Rating"),
            (
                "score",
                "Score",
                {
                    "format": {
                        "type": "number-plain",
                        "decimalPlaces": {"type": "exact", "places": 2},
                    }
                },
            ),
            ("previous_rating", "Previous rating"),
            ("change", "Change"),
            ("question", "Question"),
            ("gold_answer", "Gold answer"),
            ("genie_answer", "Genie answer"),
            ("space_variant", "Space variant"),
        ],
        "Latest answer to every question",
        "Regressions first, then lowest scores. Open the MLflow trace from the run for the full answer and SQL.",
        0,
        11,
        12,
        8,
    ),
    table(
        "run_history",
        "ds_runs",
        [
            ("run_ts", "Run (UTC)"),
            ("surface", "Surface"),
            ("space_variant", "Space variant"),
            ("questions", "Questions"),
            ("good", "Good"),
            ("acceptable", "Acceptable"),
            ("needs_improvement", "Needs improvement"),
            (
                "avg_score",
                "Avg score",
                {
                    "format": {
                        "type": "number-plain",
                        "decimalPlaces": {"type": "exact", "places": 2},
                    }
                },
            ),
            ("regressions", "Regressions"),
            ("improvements", "Improvements"),
            ("run_url", "MLflow run", {"link": {"templatedURL": "{{@}}"}}),
        ],
        "Run history",
        "One row per bench run; the report card is the genie_bench_report.html artifact on each run",
        0,
        19,
        12,
        6,
    ),
]

usage = [
    text(
        "usage_title",
        [
            "## Genie usage on the graded agents\n",
            "\n",
            "The same spaces seen through system tables: every SQL statement Genie ran "
            "(system.query.history, query_source.genie_space_id) and every Genie agent event "
            "(system.access.audit, service aibiGenie). Last 14 days.",
        ],
        0,
        0,
        12,
        2,
    ),
    {
        "widget": {
            "name": "genie_statements",
            "queries": [
                {
                    "name": "main_query",
                    "query": {
                        "datasetName": "ds_genie_queries",
                        "fields": [
                            {"name": "hour", "expression": "`hour`"},
                            {
                                "name": "sum(statements)",
                                "expression": "SUM(`statements`)",
                            },
                            {
                                "name": "execution_status",
                                "expression": "`execution_status`",
                            },
                        ],
                        "disaggregated": False,
                    },
                }
            ],
            "spec": {
                "version": 3,
                "widgetType": "bar",
                "encodings": {
                    "x": {
                        "fieldName": "hour",
                        "scale": {"type": "temporal"},
                        "displayName": "Hour",
                    },
                    "y": {
                        "fieldName": "sum(statements)",
                        "scale": {"type": "quantitative"},
                        "displayName": "SQL statements",
                    },
                    "color": {
                        "fieldName": "execution_status",
                        "scale": {
                            "type": "categorical",
                            "mappings": [
                                {"value": "FINISHED", "color": "#2FA37A"},
                                {"value": "FAILED", "color": "#E8543E"},
                                {"value": "CANCELED", "color": "#9AA8AE"},
                            ],
                        },
                        "displayName": "Status",
                    },
                },
                "frame": {
                    "showTitle": True,
                    "title": "SQL statements Genie ran",
                    "showDescription": True,
                    "description": "system.query.history · failed spikes feed the daily alert",
                },
            },
        },
        "position": {"x": 0, "y": 2, "width": 6, "height": 6},
    },
    {
        "widget": {
            "name": "genie_events",
            "queries": [
                {
                    "name": "main_query",
                    "query": {
                        "datasetName": "ds_genie_audit",
                        "fields": [
                            {"name": "hour", "expression": "`hour`"},
                            {"name": "sum(events)", "expression": "SUM(`events`)"},
                            {"name": "action_name", "expression": "`action_name`"},
                        ],
                        "disaggregated": False,
                    },
                }
            ],
            "spec": {
                "version": 3,
                "widgetType": "bar",
                "encodings": {
                    "x": {
                        "fieldName": "hour",
                        "scale": {"type": "temporal"},
                        "displayName": "Hour",
                    },
                    "y": {
                        "fieldName": "sum(events)",
                        "scale": {"type": "quantitative"},
                        "displayName": "Events",
                    },
                    "color": {
                        "fieldName": "action_name",
                        "scale": {"type": "categorical"},
                        "displayName": "Action",
                    },
                },
                "frame": {
                    "showTitle": True,
                    "title": "Genie agent events",
                    "showDescription": True,
                    "description": "system.access.audit · aibiGenie: conversations, feedback, review requests",
                },
            },
        },
        "position": {"x": 6, "y": 2, "width": 6, "height": 6},
    },
]

dashboard = {
    "datasets": DATASETS,
    "pages": [
        {
            "name": "quality",
            "displayName": "Quality and drift",
            "pageType": "PAGE_TYPE_CANVAS",
            "layoutVersion": "GRID_V1",
            "layout": quality,
        },
        {
            "name": "usage",
            "displayName": "Usage",
            "pageType": "PAGE_TYPE_CANVAS",
            "layoutVersion": "GRID_V1",
            "layout": usage,
        },
    ],
    "uiSettings": {
        "theme": {
            "canvasBackgroundColor": {"light": "#F9F7F4", "dark": "#11171C"},
            "widgetBackgroundColor": {"light": "#FFFFFF", "dark": "#1B3139"},
            "widgetBorderColor": {"light": "#FFFFFF", "dark": "#1B3139"},
            "fontColor": {"light": "#1B3139", "dark": "#EEEDE9"},
            "selectionColor": {"light": "#2272B4", "dark": "#8ACAFF"},
            "visualizationColors": [
                "#FF3621",
                "#2272B4",
                "#2FA37A",
                "#E3B34C",
                "#7E5BA6",
                "#00A3B4",
                "#C98552",
            ],
            "widgetHeaderAlignment": "LEFT",
        }
    },
}

out = os.path.join(
    os.path.dirname(__file__),
    "..",
    "src",
    "dashboard",
    "genie_quality_monitor.lvdash.json",
)
with open(out, "w") as f:
    json.dump(dashboard, f, indent=1)
    f.write("\n")
print("wrote", os.path.abspath(out))
