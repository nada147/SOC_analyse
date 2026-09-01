"""
Loads the MITRE ATT&CK technique table (built by soc_triage_online.rag.indexers.mitre_attack)
into memory and exposes exact-match, O(1) lookups by technique_id for graph nodes.
"""

import logging

import pandas as pd

from soc_triage_online.config.settings import MITRE_TECHNIQUES_FILE

logger = logging.getLogger(__name__)

# Module-level cache: loaded lazily on first lookup, then reused for the process lifetime.
_mitre_techniques_df = None


def _normalize_technique_id(technique_id):
    """Normalize a technique_id for lookup (tolerates stray whitespace/casing, e.g. " t1078 ")."""
    return technique_id.strip().upper()


def _load_mitre_techniques(path=MITRE_TECHNIQUES_FILE):
    """Load the mitre_techniques parquet file, indexed on technique_id."""
    df = pd.read_parquet(path)
    return df.set_index("technique_id")


def _get_mitre_techniques_df():
    """Return the cached MITRE technique table, loading it on first use."""
    global _mitre_techniques_df
    if _mitre_techniques_df is None:
        logger.info("Loading MITRE ATT&CK technique table from %s", MITRE_TECHNIQUES_FILE)
        _mitre_techniques_df = _load_mitre_techniques()
    return _mitre_techniques_df


def lookup_mitre_technique(technique_id):
    """
    Look up a single MITRE ATT&CK technique by id (e.g. "T1078" or a sub-technique "T1078.004").

    :param technique_id: technique id string; normalized internally (.strip().upper())
    :return: dict with all table fields (technique_id, name, description, tactics,
        is_subtechnique, parent_technique_id), or None if the id isn't in the table.
    """
    df = _get_mitre_techniques_df()
    key = _normalize_technique_id(technique_id)
    if key not in df.index:
        return None

    result = df.loc[key].to_dict()
    result["technique_id"] = key
    return result


def lookup_multiple_techniques(technique_ids):
    """
    Look up several MITRE ATT&CK techniques at once.

    :param technique_ids: either a ";"-separated string, as found in GUIDE's MitreTechniques
        column (e.g. "T1078;T1110"), or an iterable of technique id strings.
    :return: list of dicts, one per technique that was found. Ids not present in the table are
        skipped (and logged) rather than raising -- a triage alert citing an unknown/renamed
        technique id should not blow up the pipeline.
    """
    if isinstance(technique_ids, str):
        technique_ids = technique_ids.split(";")

    results = []
    for raw_id in technique_ids:
        raw_id = (raw_id or "").strip()
        if not raw_id:
            continue

        result = lookup_mitre_technique(raw_id)
        if result is None:
            logger.warning("MITRE technique_id=%r not found in the technique table, skipping", raw_id)
            continue
        results.append(result)

    return results
