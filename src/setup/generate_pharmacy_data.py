# Databricks notebook source
# MAGIC %md
# MAGIC # Synthetic pharmacy operations data for the Genie quality monitor
# MAGIC
# MAGIC Builds a small, fully synthetic prescription-fill domain (no real patients, pharmacies or
# MAGIC prices) so a Genie agent has something realistic to answer about:
# MAGIC
# MAGIC - `pharmacies` - 40 dispensing locations (retail partners, mail order, central fill)
# MAGIC - `fills` - about 170k prescription fills, Oct 2025 to Sep 2026
# MAGIC - `fill_metrics` - the governed UC metric view the Genie agent reads
# MAGIC
# MAGIC Generation is deterministic (fixed seed, fixed calendar), so the gold answers pinned in
# MAGIC `genie_bench/questions.yaml` stay true across reruns.

# COMMAND ----------

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "genie_monitoring_demo")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
FQ = f"`{CATALOG}`.`{SCHEMA}`"
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {FQ}")

# COMMAND ----------

import hashlib

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261013)

REGIONS = {
    "Northeast": ["PA", "NY", "NJ", "MA"],
    "Southeast": ["FL", "GA", "NC"],
    "Midwest": ["OH", "IL", "MI"],
    "Southwest": ["TX", "AZ"],
    "West": ["CA", "WA", "CO"],
}
CITY = {
    "PA": "Harrisburg",
    "NY": "Albany",
    "NJ": "Newark",
    "MA": "Worcester",
    "FL": "Tampa",
    "GA": "Savannah",
    "NC": "Raleigh",
    "OH": "Columbus",
    "IL": "Peoria",
    "MI": "Lansing",
    "TX": "El Paso",
    "AZ": "Tucson",
    "CA": "Fresno",
    "WA": "Spokane",
    "CO": "Pueblo",
}
RETAIL_BRANDS = [
    "Corner Rx",
    "Main Street Pharmacy",
    "Valley Drug",
    "Community Rx",
    "Riverside Pharmacy",
]

pharmacies = []
pid = 100
states = [s for r in REGIONS.values() for s in r]
region_of = {s: r for r, ss in REGIONS.items() for s in ss}
for i in range(30):
    st = states[i % len(states)]
    pid += 1
    pharmacies.append(
        (
            f"PH{pid}",
            f"{RETAIL_BRANDS[i % len(RETAIL_BRANDS)]} {CITY[st]}",
            "Retail partner",
            st,
            region_of[st],
        )
    )
for st in ["OH", "TX", "NJ", "CA", "GA", "IL"]:
    pid += 1
    pharmacies.append(
        (f"PH{pid}", f"Mail order {CITY[st]}", "Mail order", st, region_of[st])
    )
for st in ["PA", "AZ", "NC", "WA"]:
    pid += 1
    pharmacies.append(
        (f"PH{pid}", f"Central fill {CITY[st]}", "Central fill", st, region_of[st])
    )
pharm_df = pd.DataFrame(
    pharmacies,
    columns=["pharmacy_id", "pharmacy_name", "partner_type", "state", "region"],
)

DRUGS = [
    # name, class, generic, mean list price (USD per fill)
    ("Atorvastatin", "Cardiovascular", True, 45),
    ("Lisinopril", "Cardiovascular", True, 30),
    ("Amlodipine", "Cardiovascular", True, 35),
    ("Losartan", "Cardiovascular", True, 40),
    ("Metoprolol", "Cardiovascular", True, 32),
    ("Apixaban", "Cardiovascular", False, 560),
    ("Metformin", "Diabetes", True, 25),
    ("Glipizide", "Diabetes", True, 28),
    ("Empagliflozin", "Diabetes", False, 620),
    ("Sitagliptin", "Diabetes", False, 540),
    ("Sertraline", "Mental health", True, 38),
    ("Escitalopram", "Mental health", True, 40),
    ("Bupropion", "Mental health", True, 55),
    ("Trazodone", "Mental health", True, 30),
    ("Amoxicillin", "Anti-infective", True, 18),
    ("Azithromycin", "Anti-infective", True, 24),
    ("Valacyclovir", "Anti-infective", True, 70),
    ("Albuterol", "Respiratory", True, 60),
    ("Montelukast", "Respiratory", True, 42),
    ("Budesonide-formoterol", "Respiratory", False, 380),
    ("Meloxicam", "Pain and inflammation", True, 22),
    ("Gabapentin", "Pain and inflammation", True, 35),
    ("Celecoxib", "Pain and inflammation", True, 48),
    ("Tretinoin", "Dermatology", True, 90),
    ("Triamcinolone", "Dermatology", True, 26),
]
drug_w = np.array(
    [9, 8, 7, 6, 6, 3, 9, 4, 2.5, 2, 7, 6, 4, 4, 5, 4, 3, 4, 4, 2, 4, 5, 2, 2, 2],
    dtype=float,
)
drug_w /= drug_w.sum()

# COMMAND ----------

months = pd.date_range("2025-10-01", "2026-09-01", freq="MS")
retail_idx = np.where(pharm_df.partner_type == "Retail partner")[0]
mail_idx = np.where(pharm_df.partner_type == "Mail order")[0]
central_idx = np.where(pharm_df.partner_type == "Central fill")[0]
CANCEL = {
    "Northeast": 0.050,
    "Southeast": 0.055,
    "Midwest": 0.060,
    "Southwest": 0.088,
    "West": 0.052,
}
REJECT = 0.025

frames = []
for m_i, month in enumerate(months):
    n = int(12000 * (1.03**m_i))
    days_in_month = (month + pd.offsets.MonthEnd(0)).day
    # Submission time: business-hours weighted
    day = rng.integers(0, days_in_month, n)
    hour = np.clip(rng.normal(13, 3.2, n), 0, 23.99)
    submitted = month + pd.to_timedelta(day, "D") + pd.to_timedelta(hour, "h")
    submitted = submitted.floor("min")
    home_share = 0.30 + 0.012 * m_i
    channel = np.where(rng.random(n) < home_share, "Home delivery", "Pickup")
    # Pickup only at retail partners; home delivery from mail order, central fill or retail courier
    r = rng.random(n)
    ph = np.where(
        channel == "Pickup",
        rng.choice(retail_idx, n),
        np.where(
            r < 0.40,
            rng.choice(mail_idx, n),
            np.where(r < 0.75, rng.choice(central_idx, n), rng.choice(retail_idx, n)),
        ),
    )
    region = pharm_df.region.values[ph]
    partner = pharm_df.partner_type.values[ph]
    d = rng.choice(len(DRUGS), n, p=drug_w)
    u = rng.random(n)
    p_cancel = np.vectorize(CANCEL.get)(region)
    status = np.where(
        u < p_cancel, "CANCELLED", np.where(u < p_cancel + REJECT, "REJECTED", "FILLED")
    )
    # Fill turnaround in hours by partner type (central fill improves over the year)
    central_mean = 12.0 - 0.35 * m_i
    mean_tat = np.where(
        partner == "Retail partner",
        4.5,
        np.where(partner == "Mail order", 22.0, central_mean),
    )
    tat = rng.gamma(4.0, mean_tat / 4.0)
    filled = submitted + pd.to_timedelta(tat, "h")
    # Delivery hours for home delivery by partner type; on time means within 48 hours of the fill
    mean_del = np.where(
        partner == "Retail partner", 20.0, np.where(partner == "Mail order", 52.0, 30.0)
    )
    dlv = rng.gamma(6.0, mean_del / 6.0)
    delivered = filled + pd.to_timedelta(dlv, "h")
    is_filled = status == "FILLED"
    is_home = channel == "Home delivery"
    list_mean = np.array([DRUGS[k][3] for k in d], dtype=float)
    generic = np.array([DRUGS[k][2] for k in d])
    list_price = np.round(rng.lognormal(np.log(list_mean), 0.18), 2)
    discount = np.where(generic, rng.uniform(0.15, 0.35, n), rng.uniform(0.60, 0.85, n))
    customer_price = np.round(list_price * discount, 2)
    days_supply = np.where(rng.random(n) < 0.7, 30, 90)
    payer = np.where(rng.random(n) < 0.58, "Cash", "Insurance")
    patient = rng.zipf(1.35, n) % 60000
    frames.append(
        pd.DataFrame(
            {
                "submitted_at": submitted,
                "filled_at": pd.Series(filled).where(is_filled).values,
                "delivered_at": pd.Series(delivered).where(is_filled & is_home).values,
                "fill_status": status,
                "channel": channel,
                "pharmacy_id": pharm_df.pharmacy_id.values[ph],
                "drug_name": [DRUGS[k][0] for k in d],
                "drug_class": [DRUGS[k][1] for k in d],
                "is_generic": generic,
                "payer_type": payer,
                "days_supply": days_supply,
                "list_price": list_price,
                "customer_price": customer_price,
                "patient_key": [f"PT{p:06d}" for p in patient],
            }
        )
    )

fills = (
    pd.concat(frames, ignore_index=True)
    .sort_values("submitted_at")
    .reset_index(drop=True)
)
fills.insert(0, "fill_id", [f"F{i:08d}" for i in range(1, len(fills) + 1)])
fills.insert(
    1,
    "rx_id",
    [
        f"RX{hashlib.sha256(f'{p}-{d}'.encode()).hexdigest()[:10].upper()}"
        for p, d in zip(fills.patient_key, fills.drug_name)
    ],
)
print(len(fills), "fills;", fills.submitted_at.min(), "to", fills.submitted_at.max())

# COMMAND ----------

from pyspark.sql import types as T

pharm_schema = T.StructType(
    [
        T.StructField("pharmacy_id", T.StringType()),
        T.StructField("pharmacy_name", T.StringType()),
        T.StructField("partner_type", T.StringType()),
        T.StructField("state", T.StringType()),
        T.StructField("region", T.StringType()),
    ]
)
fill_schema = T.StructType(
    [
        T.StructField("fill_id", T.StringType()),
        T.StructField("rx_id", T.StringType()),
        T.StructField("submitted_at", T.TimestampType()),
        T.StructField("filled_at", T.TimestampType()),
        T.StructField("delivered_at", T.TimestampType()),
        T.StructField("fill_status", T.StringType()),
        T.StructField("channel", T.StringType()),
        T.StructField("pharmacy_id", T.StringType()),
        T.StructField("drug_name", T.StringType()),
        T.StructField("drug_class", T.StringType()),
        T.StructField("is_generic", T.BooleanType()),
        T.StructField("payer_type", T.StringType()),
        T.StructField("days_supply", T.IntegerType()),
        T.StructField("list_price", T.DoubleType()),
        T.StructField("customer_price", T.DoubleType()),
        T.StructField("patient_key", T.StringType()),
    ]
)

spark.sql("SET TIME ZONE 'UTC'")
fills["days_supply"] = fills["days_supply"].astype("int32")
fills_cols = [f.name for f in fill_schema.fields]
(
    spark.createDataFrame(pharm_df, schema=pharm_schema)
    .write.mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{FQ}.pharmacies")
)
(
    spark.createDataFrame(fills[fills_cols], schema=fill_schema)
    .write.mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{FQ}.fills")
)
print(spark.table(f"{FQ}.fills").count(), "rows written")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Unity Catalog comments
# MAGIC Genie reads table and column comments as context, so every column gets one.

# COMMAND ----------

TABLE_COMMENTS = {
    "pharmacies": "Synthetic dispensing locations: retail partners, mail-order and central-fill pharmacies. One row per pharmacy.",
    "fills": "Synthetic prescription fills, Oct 2025 to Sep 2026. One row per fill request. Timestamps are UTC.",
}
COLUMN_COMMENTS = {
    "pharmacies": {
        "pharmacy_id": "Pharmacy identifier (PH + number). Join key to fills.pharmacy_id.",
        "pharmacy_name": "Display name of the pharmacy location.",
        "partner_type": "Retail partner, Mail order or Central fill.",
        "state": "Two-letter US state of the pharmacy.",
        "region": "US region: Northeast, Southeast, Midwest, Southwest or West.",
    },
    "fills": {
        "fill_id": "Fill request identifier. Primary key.",
        "rx_id": "Prescription identifier; refills of the same prescription share it.",
        "submitted_at": "When the fill request was submitted (UTC). Use for date and quarter filters.",
        "filled_at": "When the pharmacy completed the fill (UTC). Null unless fill_status = FILLED.",
        "delivered_at": "When a home-delivery fill reached the patient (UTC). Null for pickup and unfilled requests.",
        "fill_status": "FILLED, CANCELLED (by patient or prescriber) or REJECTED (by payer or pharmacist).",
        "channel": "Pickup or Home delivery.",
        "pharmacy_id": "Dispensing pharmacy. Join to pharmacies.pharmacy_id.",
        "drug_name": "Generic (non-proprietary) drug name.",
        "drug_class": "Therapeutic class of the drug.",
        "is_generic": "True when the dispensed product is a generic.",
        "payer_type": "Cash or Insurance.",
        "days_supply": "Days of medication supplied: 30 or 90.",
        "list_price": "List price of the fill in USD.",
        "customer_price": "Price the customer paid in USD. Savings = list_price - customer_price.",
        "patient_key": "Synthetic patient surrogate key. Not a real identifier.",
    },
}
for table, comment in TABLE_COMMENTS.items():
    spark.sql(f"COMMENT ON TABLE {FQ}.{table} IS '{comment}'")
    for col, ccomment in COLUMN_COMMENTS[table].items():
        spark.sql(f"ALTER TABLE {FQ}.{table} ALTER COLUMN {col} COMMENT '{ccomment}'")
spark.sql(
    f"ALTER TABLE {FQ}.fills SET TAGS ('dataset_origin' = 'synthetic_demo', 'domain' = 'operations')"
)
spark.sql(
    f"ALTER TABLE {FQ}.pharmacies SET TAGS ('dataset_origin' = 'synthetic_demo', 'domain' = 'operations')"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## The governed metric view
# MAGIC One definition per KPI. The Genie agent reads this view, not the base tables.

# COMMAND ----------

METRIC_VIEW_YAML = f"""
version: 1.1
comment: "Pharmacy operations KPIs: fill rate, turnaround, on-time delivery, savings. Synthetic demo data. Quarters are calendar quarters; timestamps are UTC."
source: {CATALOG}.{SCHEMA}.fills
joins:
  - name: pharmacy
    source: {CATALOG}.{SCHEMA}.pharmacies
    on: source.pharmacy_id = pharmacy.pharmacy_id
fields:
  - name: Submitted Date
    expr: DATE(submitted_at)
    comment: "Date the fill request was submitted (UTC)."
  - name: Submitted Month
    expr: DATE_TRUNC('MONTH', submitted_at)
    comment: "First day of the month the fill request was submitted."
  - name: Submitted Quarter
    expr: CONCAT(YEAR(submitted_at), '-Q', QUARTER(submitted_at))
    comment: "Calendar quarter of submission, for example 2026-Q3 (July to September 2026)."
  - name: Channel
    expr: channel
    comment: "Pickup or Home delivery."
  - name: Fill Status
    expr: fill_status
    comment: "FILLED, CANCELLED or REJECTED."
  - name: Drug Class
    expr: drug_class
    comment: "Therapeutic class."
  - name: Drug Name
    expr: drug_name
  - name: Is Generic
    expr: is_generic
  - name: Payer Type
    expr: payer_type
  - name: Pharmacy Name
    expr: pharmacy.pharmacy_name
  - name: Partner Type
    expr: pharmacy.partner_type
    comment: "Retail partner, Mail order or Central fill."
  - name: Region
    expr: pharmacy.region
  - name: State
    expr: pharmacy.state
measures:
  - name: Fills Submitted
    expr: COUNT(1)
    comment: "All fill requests, whatever their status."
  - name: Fills Completed
    expr: COUNT_IF(fill_status = 'FILLED')
    comment: "Fill requests with fill_status = FILLED."
  - name: Fill Rate
    expr: COUNT_IF(fill_status = 'FILLED') / COUNT(1)
    comment: "Fills completed divided by fills submitted."
  - name: Cancellation Rate
    expr: COUNT_IF(fill_status = 'CANCELLED') / COUNT(1)
    comment: "Cancelled requests divided by fills submitted."
  - name: Rejection Rate
    expr: COUNT_IF(fill_status = 'REJECTED') / COUNT(1)
  - name: Avg Turnaround Hours
    expr: AVG(CASE WHEN fill_status = 'FILLED' THEN (unix_timestamp(filled_at) - unix_timestamp(submitted_at)) / 3600.0 END)
    comment: "Average hours from submission to fill, completed fills only."
  - name: On-Time Delivery Rate
    expr: COUNT_IF(delivered_at IS NOT NULL AND delivered_at <= filled_at + INTERVAL 48 HOURS) / COUNT_IF(delivered_at IS NOT NULL)
    comment: "Home-delivery fills delivered within 48 hours of the fill, divided by delivered home-delivery fills. Pickup is excluded."
  - name: Generic Fill Share
    expr: COUNT_IF(fill_status = 'FILLED' AND is_generic) / COUNT_IF(fill_status = 'FILLED')
    comment: "Share of completed fills that were generics."
  - name: Customer Savings
    expr: SUM(CASE WHEN fill_status = 'FILLED' THEN list_price - customer_price END)
    comment: "List price minus customer price, completed fills only, USD."
  - name: Customer Spend
    expr: SUM(CASE WHEN fill_status = 'FILLED' THEN customer_price END)
    comment: "What customers paid on completed fills, USD."
  - name: Unique Patients
    expr: COUNT(DISTINCT CASE WHEN fill_status = 'FILLED' THEN patient_key END)
    comment: "Distinct patients with at least one completed fill."
"""
spark.sql(
    f"CREATE OR REPLACE VIEW {FQ}.fill_metrics WITH METRICS LANGUAGE YAML AS $${METRIC_VIEW_YAML}$$"
)
spark.sql(
    f"ALTER VIEW {FQ}.fill_metrics SET TAGS ('dataset_origin' = 'synthetic_demo', 'domain' = 'operations')"
)
display(
    spark.sql(
        f"""
  SELECT `Submitted Quarter`, MEASURE(`Fill Rate`) AS fill_rate, MEASURE(`On-Time Delivery Rate`) AS on_time
  FROM {FQ}.fill_metrics GROUP BY ALL ORDER BY 1
"""
    )
)
