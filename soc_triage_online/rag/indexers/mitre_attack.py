"""
Builds the MITRE ATT&CK technique lookup table (technique_id -> name/description/tactics)
from the public enterprise-attack STIX 2.1 bundle.

This is an exact-match reference table, not a RAG index: no embeddings, no Chroma. Same
family as soc_triage_online.rag.indexers.entity_history -- a dict-like table built once and
queried in O(1) -- see soc_triage_online.connectors.mitre_lookup for the read side.
"""

import json
import logging
import os
import urllib.request

import pandas as pd

from soc_triage_online.config.settings import MITRE_ATTACK_RAW_JSON, MITRE_ATTACK_URL, MITRE_TECHNIQUES_FILE

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_DOWNLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MB, read in chunks rather than loading the whole response at once

OUTPUT_COLUMNS = ["technique_id", "name", "description", "tactics", "is_subtechnique", "parent_technique_id"]

# Long-form STIX descriptions are trimmed so a single technique doesn't dominate an LLM prompt.
DESCRIPTION_MAX_LENGTH = 500


def download_mitre_attack(dest_path=MITRE_ATTACK_RAW_JSON, force_refresh=False):
    """
    Download the public MITRE ATT&CK enterprise STIX 2.1 bundle to dest_path, once.

    :param dest_path: where to save the raw JSON bundle
    :param force_refresh: if True, re-download even if dest_path already exists (default:
        False -- do not re-fetch ~40+ MB on every pipeline run)
    :return: dest_path
    """
    if os.path.exists(dest_path) and not force_refresh:
        logger.info("MITRE ATT&CK bundle already present at %s, skipping download "
                    "(pass force_refresh=True to re-download)", dest_path)
        return dest_path

    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    logger.info("Downloading MITRE ATT&CK enterprise bundle from %s ...", MITRE_ATTACK_URL)

    request = urllib.request.Request(MITRE_ATTACK_URL, headers={"User-Agent": "soc_triage_online/1.0"})
    tmp_path = dest_path + ".part"
    bytes_written = 0
    try:
        with urllib.request.urlopen(request, timeout=60) as response, open(tmp_path, "wb") as out_file:
            while True:
                chunk = response.read(_DOWNLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                out_file.write(chunk)
                bytes_written += len(chunk)
        os.replace(tmp_path, dest_path)  # atomic: a failed/partial download never clobbers a good cache
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

    logger.info("Downloaded MITRE ATT&CK bundle: %.1f MB -> %s", bytes_written / (1024 * 1024), dest_path)
    return dest_path


def _extract_technique_id(obj):
    """Pull the "T1234"/"T1234.001"-style id from an attack-pattern's external_references."""
    for ref in obj.get("external_references") or []:
        if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
            return ref["external_id"]
    return None


def _extract_tactics(obj):
    """Pull the enterprise-attack kill-chain phase names (tactics) an attack-pattern belongs to."""
    tactics = []
    for phase in obj.get("kill_chain_phases") or []:
        if phase.get("kill_chain_name") == "mitre-attack" and phase.get("phase_name"):
            tactics.append(phase["phase_name"])
    return tactics


def build_mitre_technique_table(raw_json_path):
    """
    Extract a flat technique lookup table from the raw STIX enterprise-attack bundle.

    Keeps only non-revoked, non-deprecated attack-pattern objects (current techniques and
    sub-techniques). An attack-pattern with no mitre-attack external_id is skipped and logged
    -- a defensive fallback, not expected to trigger on this dataset in practice.

    :param raw_json_path: path to the raw STIX JSON bundle (see download_mitre_attack)
    :return: DataFrame with columns OUTPUT_COLUMNS, one row per technique/sub-technique
    """
    with open(raw_json_path, "r", encoding="utf-8") as f:
        bundle = json.load(f)

    records = []
    skipped_no_id = 0
    for obj in bundle.get("objects", []):
        if obj.get("type") != "attack-pattern":
            continue
        if obj.get("revoked") is True or obj.get("x_mitre_deprecated") is True:
            continue

        technique_id = _extract_technique_id(obj)
        if not technique_id:
            skipped_no_id += 1
            continue

        description = obj.get("description") or ""
        if len(description) > DESCRIPTION_MAX_LENGTH:
            description = description[:DESCRIPTION_MAX_LENGTH].rstrip() + "..."

        is_subtechnique = "." in technique_id
        parent_technique_id = technique_id.split(".")[0] if is_subtechnique else None

        records.append({
            "technique_id": technique_id,
            "name": obj.get("name") or "",
            "description": description,
            "tactics": _extract_tactics(obj),
            "is_subtechnique": is_subtechnique,
            "parent_technique_id": parent_technique_id,
        })

    if skipped_no_id:
        logger.warning("Skipped %d attack-pattern object(s) with no mitre-attack external_id", skipped_no_id)

    df = pd.DataFrame(records, columns=OUTPUT_COLUMNS)
    logger.info("Extracted %d MITRE ATT&CK techniques/sub-techniques from %s", len(df), raw_json_path)
    return df


def save_mitre_technique_table(df, output_path=MITRE_TECHNIQUES_FILE):
    """Save the extracted technique table to a single parquet file, creating its directory."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_parquet(output_path, index=False)
    logger.info("Saved MITRE technique table (%d rows) to %s", len(df), output_path)


if __name__ == "__main__":
    download_mitre_attack(MITRE_ATTACK_RAW_JSON)
    technique_df = build_mitre_technique_table(MITRE_ATTACK_RAW_JSON)
    save_mitre_technique_table(technique_df)

    print("\n=== MITRE ATT&CK technique table ===")
    print("Total techniques + sub-techniques: %d" % len(technique_df))
    print(technique_df["is_subtechnique"].value_counts().rename("count"))
