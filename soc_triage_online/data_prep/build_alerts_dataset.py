"""
Exports GUIDE alerts with their FULL evidence set (every row for a given
(OrgId, IncidentId, AlertId), not just the single "Impacted" row used elsewhere in this
project) into one structured JSON file: a metadata envelope + a list of alerts, each carrying
its list of raw evidence rows. Gives downstream consumers (e.g. the investigation agent) access
to every entity mentioned across an alert's evidence, not just whatever happened to be on one row.
"""

import datetime
import json
import logging
import os

import pandas as pd

from soc_triage_online.config.settings import ALERTS_DATASET_FILE, RAW_GUIDE_TEST_PATH

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Columns kept in each evidence record -- the subset relevant to triage context. Drops mostly
# empty / low-signal raw columns (Id, AlertTitle, ActionGrouped/ActionGranular,
# RegistryValueName/Data, Application*, ThreatFamily, ResourceIdName/Type, Roles, OSVersion,
# AntispamDirection, State, City).
EVIDENCE_COLUMNS = [
    "OrgId", "IncidentId", "AlertId", "IncidentGrade", "Category", "DetectorId",
    "MitreTechniques", "Timestamp", "SuspicionLevel", "LastVerdict", "OSFamily", "CountryCode",
    "EntityType", "EvidenceRole", "DeviceId", "Sha256", "IpAddress", "Url", "AccountSid",
    "AccountUpn", "AccountObjectId", "AccountName", "DeviceName", "NetworkMessageId",
    "EmailClusterId", "RegistryKey", "FileName", "FolderPath",
]

ALERT_KEY_COLUMNS = ["OrgId", "IncidentId", "AlertId"]

DEFAULT_GRADES = ("BenignPositive", "FalsePositive", "TruePositive")


def _row_to_evidence_dict(row):
    """Cast every field to a string (matching the target schema), keeping real nulls as null."""
    record = {}
    for col in EVIDENCE_COLUMNS:
        value = row[col]
        record[col] = None if pd.isna(value) else str(value)
    return record


def load_evidence(raw_path, columns=EVIDENCE_COLUMNS):
    """Load the raw GUIDE parquet (only the needed columns), dropping evidence with no verdict."""
    df = pd.read_parquet(raw_path, columns=columns)
    df = df[df["IncidentGrade"].notna()]
    return df


def build_alerts_dataset(df):
    """
    Group ALL evidence rows by (OrgId, IncidentId, AlertId) into one alert record per group,
    each carrying its full list of raw evidence rows.

    Intended for bounded subsets (see sample_alerts_dataset) -- running this over the full
    GUIDE_test.parquet (hundreds of thousands of alerts) would produce a multi-gigabyte JSON.

    :param df: DataFrame with at least EVIDENCE_COLUMNS, already filtered to non-null IncidentGrade
    :return: list of dicts: {IncidentGrade, OrgId, IncidentId, AlertId, evidence: [...]}
    """
    alerts = []
    for (org_id, incident_id, alert_id), group in df.groupby(ALERT_KEY_COLUMNS, sort=False):
        grades = group["IncidentGrade"].unique()
        if len(grades) > 1:
            logger.warning(
                "Alert (OrgId=%s, IncidentId=%s, AlertId=%s) has inconsistent IncidentGrade "
                "across its evidence rows: %s -- using the first one.",
                org_id, incident_id, alert_id, grades,
            )
        alerts.append({
            "IncidentGrade": str(grades[0]),
            "OrgId": int(org_id),
            "IncidentId": int(incident_id),
            "AlertId": int(alert_id),
            "evidence": [_row_to_evidence_dict(row) for _, row in group.iterrows()],
        })
    return alerts


def sample_alerts_dataset(raw_path=RAW_GUIDE_TEST_PATH, alerts_per_grade=3, grades=DEFAULT_GRADES):
    """
    Build a small, bounded alerts dataset: up to `alerts_per_grade` alerts per requested grade,
    each with its FULL evidence set (see build_alerts_dataset's size caveat for why this is
    bounded rather than exporting every alert in the file).
    """
    df = load_evidence(raw_path)

    picked_keys = []
    for grade in grades:
        grade_df = df[df["IncidentGrade"] == grade]
        keys = grade_df[ALERT_KEY_COLUMNS].drop_duplicates().head(alerts_per_grade)
        if len(keys) < alerts_per_grade:
            logger.warning("Only found %d/%d alerts with IncidentGrade=%s", len(keys), alerts_per_grade, grade)
        picked_keys.append(keys)

    picked_keys_df = pd.concat(picked_keys, ignore_index=True)
    subset = df.merge(picked_keys_df, on=ALERT_KEY_COLUMNS, how="inner")

    return build_alerts_dataset(subset)


def save_alerts_dataset(alerts, source_file, output_path=ALERTS_DATASET_FILE):
    """Save the alerts (wrapped in a metadata envelope) to a single JSON file."""
    payload = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source_file": str(source_file),
        "alert_count": len(alerts),
        "alerts": alerts,
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
    logger.info("Saved %d alert(s) (with full evidence) to %s", len(alerts), output_path)
    return payload


if __name__ == "__main__":
    dataset_alerts = sample_alerts_dataset()
    save_alerts_dataset(dataset_alerts, source_file=RAW_GUIDE_TEST_PATH)

    print("\n=== alerts dataset summary ===")
    print("Total alerts: %d" % len(dataset_alerts))
    for alert in dataset_alerts:
        print("  IncidentGrade=%-14s OrgId=%s IncidentId=%s AlertId=%s evidence_rows=%d" % (
            alert["IncidentGrade"], alert["OrgId"], alert["IncidentId"], alert["AlertId"],
            len(alert["evidence"]),
        ))
