"""
Loads the CISA COUN7ER countermeasure table (built by soc_triage_online.rag.indexers.coun7er)
into memory and exposes exact-match lookups by technique_id for graph nodes.

COUN7ER is provided "as is" by CISA, with no guarantee of accuracy or completeness -- callers
(and the LLM prompt built on top of this) should treat results as suggestions for an analyst to
validate, never as actions to execute automatically.
"""

import logging

import pandas as pd

from soc_triage_online.config.settings import COUN7ER_COUNTERMEASURES_FILE

logger = logging.getLogger(__name__)

# Module-level cache: loaded lazily on first lookup, then reused for the process lifetime.
# {technique_id: [countermeasure_dict, ...]} -- a technique can have zero, one, or several
# countermeasures, so this is a plain dict of lists rather than a unique-index DataFrame.
_countermeasures_by_technique = None


def _normalize_technique_id(technique_id):
    """Normalize a technique_id for lookup (tolerates stray whitespace/casing, e.g. " t1078 ")."""
    return technique_id.strip().upper()


def _load_countermeasures_by_technique(path=COUN7ER_COUNTERMEASURES_FILE):
    """Load the coun7er_countermeasures parquet file and group it into {technique_id: [rows]}."""
    df = pd.read_parquet(path)
    grouped = {}
    for technique_id, group in df.groupby("technique_id"):
        grouped[technique_id] = group.drop(columns=["technique_id"]).to_dict(orient="records")
    return grouped


def _get_countermeasures_by_technique():
    """Return the cached {technique_id: [countermeasures]} map, loading it on first use."""
    global _countermeasures_by_technique
    if _countermeasures_by_technique is None:
        logger.info("Loading COUN7ER countermeasure table from %s", COUN7ER_COUNTERMEASURES_FILE)
        _countermeasures_by_technique = _load_countermeasures_by_technique()
    return _countermeasures_by_technique


def lookup_countermeasures(technique_id):
    """
    Look up the countermeasures known for one MITRE ATT&CK technique_id.

    :param technique_id: technique id string; normalized internally (.strip().upper())
    :return: list of countermeasure dicts (countermeasure_id, name, description,
        intended_outcome) -- empty list if none are known for this technique. Never returns
        None, so callers don't need a null check to iterate the result.
    """
    by_technique = _get_countermeasures_by_technique()
    key = _normalize_technique_id(technique_id)
    return list(by_technique.get(key, []))


def lookup_countermeasures_for_multiple(technique_ids):
    """
    Look up countermeasures for several MITRE ATT&CK techniques at once.

    :param technique_ids: either a ";"-separated string, as found in GUIDE's MitreTechniques
        column (e.g. "T1078;T1110"), or an iterable of technique id strings.
    :return: dict mapping each normalized technique_id to its list of countermeasures (possibly
        empty -- absence of countermeasures for a known technique is reported explicitly as an
        empty list, not omitted from the result).
    """
    if isinstance(technique_ids, str):
        technique_ids = technique_ids.split(";")

    results = {}
    for raw_id in technique_ids:
        raw_id = (raw_id or "").strip()
        if not raw_id:
            continue
        key = _normalize_technique_id(raw_id)
        countermeasures = lookup_countermeasures(key)
        if not countermeasures:
            logger.info("No COUN7ER countermeasure known for technique_id=%r", key)
        results[key] = countermeasures

    return results
