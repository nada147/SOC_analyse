"""
Builds the unified entity_history reference table (account/device/ip/hash verdict summaries)
from the raw evidence-level GUIDE_Train.parquet dataset.

GUIDE anonymizes numeric ids independently per column: the same integer can denote unrelated
entities across types (e.g. an AccountUpn value and a DeviceId value can collide). The output
table is therefore always keyed by the composite (entity_type, entity_id), never by entity_id
alone -- see soc_triage_online.connectors.entity_history_lookup for the read side.
"""

import logging
import os

import pandas as pd

from soc_triage_online.config.settings import ENTITY_HISTORY_FILE, RAW_GUIDE_TRAIN_PATH

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Columns needed from GUIDE_Train.parquet regardless of entity type.
BASE_COLUMNS = ["OrgId", "IncidentId", "AlertId", "EvidenceRole", "IncidentGrade", "Category", "Timestamp"]

# Maps the output entity_type label to the raw GUIDE column that carries that entity's id.
ENTITY_COLUMN_MAP = {
    "account": "AccountUpn",
    "device": "DeviceId",
    "ip": "IpAddress",
    "hash": "Sha256",
    "detector": "DetectorId",
}

# Per-column sentinel-detection threshold overrides. DetectorId has no natural "absence" value
# like the other columns: every alert has exactly one detector that fired it, so there is no
# legitimate "not applicable" case to filter out. Verified empirically on GUIDE_Train (not
# assumed): DetectorId's most frequent value (0) covers only ~14% of rows and decays smoothly
# across ~8,400 distinct detectors (774539, 597497, 491016, ... occurrences right after it) --
# the profile of a real, very active detector, not a dominant placeholder like DeviceId's
# sentinel (98799, >75% of rows). A threshold above 1.0 disables sentinel filtering for a column
# (no real fraction can ever reach it) while still logging the top value's actual share.
SENTINEL_THRESHOLD_OVERRIDES = {
    "detector": 2.0,
}

OUTPUT_COLUMNS = [
    "entity_type",
    "entity_id",
    "count_BenignPositive",
    "count_FalsePositive",
    "count_TruePositive",
    "total_occurrences",
    "tp_rate",
    "last_seen_timestamp",
    "most_common_category",
]

_GRADE_COLUMNS = ["BenignPositive", "FalsePositive", "TruePositive"]

# A column's "absence of data" sentinel is not a fixed value like -1: GUIDE anonymizes each
# column independently, so each one gets its own arbitrary sentinel integer (e.g. DeviceId's
# is 98799, IpAddress's is 360606 -- confirmed empirically, each covering >75% of rows). We
# detect it per column as "the most frequent non-null value, if it dominates the column",
# rather than trusting a hardcoded table.
SENTINEL_DETECTION_THRESHOLD = 0.10  # a value covering >=10% of rows is treated as a sentinel


def detect_sentinel_value(series, threshold=SENTINEL_DETECTION_THRESHOLD):
    """
    Detect a column's "absence of data" sentinel: its most frequent non-null value, if that
    value's share of non-null rows meets or exceeds `threshold`. Returns None if no value
    dominates the column (i.e. there is no sentinel to filter out).
    """
    non_null = series.dropna()
    if non_null.empty:
        return None, 0.0

    counts = non_null.value_counts()
    top_value = counts.index[0]
    top_frac = counts.iloc[0] / len(non_null)
    if top_frac >= threshold:
        return top_value, top_frac
    return None, top_frac


def build_entity_history(raw_path, entity_col, entity_type_label, sentinel_threshold=SENTINEL_DETECTION_THRESHOLD):
    """
    Build a verdict-history summary table for one entity type from GUIDE evidence rows.

    :param raw_path: path to GUIDE_Train.parquet (or a row subset thereof, e.g. for tests)
    :param entity_col: raw GUIDE column carrying this entity's id (e.g. "AccountUpn")
    :param entity_type_label: label stamped into the output "entity_type" column (e.g. "account")
    :param sentinel_threshold: min frequency share for a value to be treated as a sentinel
    :return: DataFrame with columns OUTPUT_COLUMNS, one row per distinct entity_id
    """
    columns = BASE_COLUMNS + [entity_col]
    df = pd.read_parquet(raw_path, columns=columns)
    rows_before_filter = len(df)

    # 1. Detect and drop the column's sentinel ("no entity of this type") value, plus nulls.
    # Never filter silently: always log which value was picked (or that none was detected).
    sentinel_value, top_frac = detect_sentinel_value(df[entity_col], threshold=sentinel_threshold)
    if sentinel_value is not None:
        logger.info(
            "entity_type=%s (column=%s): detected sentinel value=%r (%.1f%% of non-null rows) -- filtering it out",
            entity_type_label, entity_col, sentinel_value, top_frac * 100,
        )
        df = df[df[entity_col].notna() & (df[entity_col] != sentinel_value)]
    else:
        logger.info(
            "entity_type=%s (column=%s): no value reaches the %.0f%% sentinel threshold "
            "(top value covers %.1f%%) -- only dropping nulls",
            entity_type_label, entity_col, sentinel_threshold * 100, top_frac * 100,
        )
        df = df[df[entity_col].notna()]

    rows_after_sentinel_filter = len(df)
    logger.info(
        "entity_type=%s: sentinel/null filter removed %d rows (%d -> %d)",
        entity_type_label, rows_before_filter - rows_after_sentinel_filter,
        rows_before_filter, rows_after_sentinel_filter,
    )

    # 2. Dedup by (OrgId, IncidentId, AlertId), preferring the "Impacted" evidence role.
    df = df.sort_values(by="EvidenceRole", key=lambda s: s.eq("Impacted"), ascending=False, kind="mergesort")
    df = df.drop_duplicates(subset=["OrgId", "IncidentId", "AlertId"], keep="first")

    # 3. Drop rows without a verdict -- they cannot contribute to a tp_rate.
    df = df[df["IncidentGrade"].notna()]

    if df.empty:
        logger.warning("entity_type=%s: no rows left after filtering, returning an empty frame", entity_type_label)
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True, errors="coerce")

    grouped = df.groupby(entity_col)

    # 4. Per-class counts, total occurrences, tp_rate.
    grade_counts = grouped["IncidentGrade"].value_counts().unstack(fill_value=0)
    for grade in _GRADE_COLUMNS:
        if grade not in grade_counts.columns:
            grade_counts[grade] = 0
    summary = grade_counts[_GRADE_COLUMNS].rename(columns=lambda g: "count_" + g)

    summary["total_occurrences"] = summary[[
        "count_BenignPositive", "count_FalsePositive", "count_TruePositive",
    ]].sum(axis=1)
    summary["tp_rate"] = (summary["count_TruePositive"] / summary["total_occurrences"]).round(3)
    summary["last_seen_timestamp"] = grouped["Timestamp"].max()
    summary["most_common_category"] = grouped["Category"].agg(
        lambda s: s.value_counts().idxmax() if not s.empty else None
    )

    summary = summary.reset_index().rename(columns={entity_col: "entity_id"})
    summary["entity_type"] = entity_type_label

    return summary[OUTPUT_COLUMNS]


def build_all_entity_history(raw_path=RAW_GUIDE_TRAIN_PATH):
    """Build and concatenate the entity_history table for all 5 entity types into one DataFrame."""
    frames = []
    for entity_type_label, entity_col in ENTITY_COLUMN_MAP.items():
        threshold = SENTINEL_THRESHOLD_OVERRIDES.get(entity_type_label, SENTINEL_DETECTION_THRESHOLD)
        logger.info("Building entity history for entity_type=%s (column=%s)...", entity_type_label, entity_col)
        frame = build_entity_history(raw_path, entity_col, entity_type_label, sentinel_threshold=threshold)
        logger.info("entity_type=%s -> %d unique entities", entity_type_label, len(frame))
        frames.append(frame)

    return pd.concat(frames, ignore_index=True)


def save_entity_history(df, output_path=ENTITY_HISTORY_FILE):
    """Save the unified entity_history table to a single parquet file, creating its directory."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_parquet(output_path, index=False)
    logger.info("Saved entity history table (%d rows) to %s", len(df), output_path)


if __name__ == "__main__":
    unified_df = build_all_entity_history()
    save_entity_history(unified_df)

    print("\n=== total_occurrences distribution (all entity types) ===")
    print(unified_df["total_occurrences"].describe())
    print("\nPer entity_type:")
    print(unified_df.groupby("entity_type")["total_occurrences"].describe())
