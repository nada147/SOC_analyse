"""
Builds the CISA COUN7ER countermeasure lookup table (technique_id -> defensive countermeasure)
from the raw COUN7ER dataset (cisagov/playbook-ng, shared/data/datasets/coun7er/latest.json).

This is an exact-match reference table, not a RAG index: no embeddings, no Chroma. Same family
as soc_triage_online.rag.indexers.mitre_attack -- a table built once and queried in O(1) -- see
soc_triage_online.connectors.countermeasure_lookup for the read side.

DEVIATION FROM THE ORIGINAL SPEC (documented, not silently patched over): the raw COUN7ER items
have no separate "technique_ids" or "description"/"intended_outcome" fields. Each item instead
carries a `techniques` list of {"tech_id": ..., "content": None, "details": None} objects (that's
where the technique_ids actually live), and a single long `content` markdown blob with a
"## Intended Outcome" section embedded in it (that's where the description-like text lives).
This module extracts technique ids from `techniques[*].tech_id` and parses the "Intended
Outcome" section out of `content` via a regex -- confirmed present on all 152/152 items in the
dataset at the time this was written.
"""

import json
import logging
import os
import re

import pandas as pd

from soc_triage_online.config.settings import COUN7ER_COUNTERMEASURES_FILE, COUN7ER_RAW_JSON

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

OUTPUT_COLUMNS = ["technique_id", "countermeasure_id", "name", "description", "intended_outcome"]

# Long-form description is trimmed so a single countermeasure doesn't dominate an LLM prompt.
DESCRIPTION_MAX_LENGTH = 400

_INTENDED_OUTCOME_RE = re.compile(r"##\s*Intended Outcome\s*\n+(.*?)(?=\n##|\Z)", re.DOTALL | re.IGNORECASE)


def _extract_intended_outcome(content):
    """Pull the "## Intended Outcome" section's text out of a countermeasure's markdown content."""
    if not content:
        return None
    match = _INTENDED_OUTCOME_RE.search(content)
    if not match:
        return None
    return match.group(1).strip()


def _extract_technique_ids(item):
    """Pull every technique_id this countermeasure item covers, from its `techniques` list."""
    technique_ids = []
    for entry in item.get("techniques") or []:
        tech_id = entry.get("tech_id")
        if tech_id:
            technique_ids.append(tech_id)
    return technique_ids


def build_countermeasure_table(coun7er_source_path):
    """
    Extract a (technique_id, countermeasure) pair table from the raw COUN7ER dataset: a
    countermeasure covering 3 techniques produces 3 rows, one per technique_id, all sharing the
    same countermeasure_id -- this matches mitre_techniques.parquet's per-technique granularity
    so a technique_id can be looked up directly against both tables.

    :param coun7er_source_path: path to the raw COUN7ER JSON (see download_coun7er / COUN7ER_RAW_JSON)
    :return: DataFrame with columns OUTPUT_COLUMNS, one row per (technique_id, countermeasure) pair
    """
    with open(coun7er_source_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    items = dataset.get("items", [])
    records = []
    skipped_no_techniques = 0

    for item in items:
        technique_ids = _extract_technique_ids(item)
        if not technique_ids:
            skipped_no_techniques += 1
            continue

        intended_outcome = _extract_intended_outcome(item.get("content"))
        description = intended_outcome or ""
        if len(description) > DESCRIPTION_MAX_LENGTH:
            description = description[:DESCRIPTION_MAX_LENGTH].rstrip() + "..."

        for technique_id in technique_ids:
            records.append({
                "technique_id": technique_id,
                "countermeasure_id": item.get("id"),
                "name": item.get("name") or "",
                "description": description,
                "intended_outcome": intended_outcome,
            })

    if skipped_no_techniques:
        logger.warning("Skipped %d countermeasure item(s) with no mapped technique_id "
                        "(item_count=%d)", skipped_no_techniques, len(items))

    df = pd.DataFrame(records, columns=OUTPUT_COLUMNS)
    logger.info("Extracted %d (technique_id, countermeasure) pairs from %d countermeasure "
                "item(s) in %s", len(df), len(items), coun7er_source_path)
    return df


def save_countermeasure_table(df, output_path=COUN7ER_COUNTERMEASURES_FILE):
    """Save the extracted (technique_id, countermeasure) table to a single parquet file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_parquet(output_path, index=False)
    logger.info("Saved COUN7ER countermeasure table (%d rows) to %s", len(df), output_path)


if __name__ == "__main__":
    countermeasure_df = build_countermeasure_table(COUN7ER_RAW_JSON)
    save_countermeasure_table(countermeasure_df)

    print("\n=== COUN7ER countermeasure table ===")
    print("Total (technique_id, countermeasure) pairs: %d" % len(countermeasure_df))
    print("Distinct countermeasures: %d" % countermeasure_df["countermeasure_id"].nunique())
    print("Distinct techniques covered: %d" % countermeasure_df["technique_id"].nunique())
