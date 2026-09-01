"""
Loads the unified entity_history table (built by soc_triage_online.rag.indexers.entity_history)
into memory and exposes composite-key (entity_type, entity_id) lookups for graph nodes.
"""

import logging

import pandas as pd

from soc_triage_online.config.settings import ENTITY_HISTORY_FILE

logger = logging.getLogger(__name__)

VALID_ENTITY_TYPES = ("account", "device", "ip", "hash", "detector")

# Module-level cache: loaded lazily on first lookup, then reused for the process lifetime.
_entity_history_df = None


def _load_entity_history(path=ENTITY_HISTORY_FILE):
    """Load the entity_history parquet file, indexed on the composite (entity_type, entity_id) key."""
    df = pd.read_parquet(path)
    return df.set_index(["entity_type", "entity_id"])


def _get_entity_history_df():
    """Return the cached entity_history DataFrame, loading it on first use."""
    global _entity_history_df
    if _entity_history_df is None:
        logger.info("Loading entity history table from %s", ENTITY_HISTORY_FILE)
        _entity_history_df = _load_entity_history()
    return _entity_history_df


DEFAULT_MIN_OCCURRENCES = 3


def lookup_entity_history(entity_type, entity_id, min_occurrences=DEFAULT_MIN_OCCURRENCES):
    """
    Look up verdict history for one entity, keyed by the composite (entity_type, entity_id).

    IMPORTANT: entity_id alone is NOT a safe key. GUIDE's anonymized numeric ids are assigned
    independently per column, so the same integer can denote unrelated entities across types
    (e.g. an AccountUpn value and a DeviceId value can collide). Always look up via the
    (entity_type, entity_id) pair, never via entity_id alone.

    A single (or handful of) past occurrence(s) makes tp_rate statistically meaningless (it is
    mechanically 0.0 or 1.0). Below `min_occurrences`, the history is reported as unreliable
    rather than handed to callers as if it were a real rate.

    :param entity_type: one of "account", "device", "ip", "hash", "detector"
    :param entity_id: the raw (anonymized) entity id as found in GUIDE
    :param min_occurrences: minimum total_occurrences required to trust tp_rate (default 3,
        adjustable per call)
    :return: always a dict with a "status" key:
        - "jamais_vu": entity never seen in the training history -> {"status", "total_occurrences": 0}
        - "historique_insuffisant": seen, but below min_occurrences -> {"status", "total_occurrences"}
        - "ok": reliable history -> {"status": "ok", **all history columns}
    """
    if entity_type not in VALID_ENTITY_TYPES:
        raise ValueError("entity_type must be one of {}, got {!r}".format(VALID_ENTITY_TYPES, entity_type))

    df = _get_entity_history_df()
    key = (entity_type, entity_id)
    if key not in df.index:
        return {"status": "jamais_vu", "total_occurrences": 0}

    row = df.loc[key]
    total_occurrences = int(row["total_occurrences"])
    if total_occurrences < min_occurrences:
        return {"status": "historique_insuffisant", "total_occurrences": total_occurrences}

    return dict({"status": "ok"}, **row.to_dict())


def lookup_entity_history_for_multiple(entities, min_occurrences=DEFAULT_MIN_OCCURRENCES):
    """
    Look up verdict history for several entities at once -- lets one Groq tool-call round cover
    every entity mentioned in an alert, instead of needing one round per entity (the single
    biggest reason the agent used to run out of tool budget before checking everything).

    :param entities: list of {"entity_type": ..., "entity_id": ...} dicts
    :param min_occurrences: forwarded to lookup_entity_history for every entity
    :return: list of dicts, each a lookup_entity_history() result with "entity_type" and
        "entity_id" echoed back in it so the caller can tell which result belongs to which
        entity. An entity with an invalid entity_type gets {"status": "erreur", "error": ...}
        instead of raising -- one bad entry should not abort the whole batch.
    """
    results = []
    for entity in entities:
        entity_type = entity.get("entity_type")
        entity_id = entity.get("entity_id")
        try:
            result = lookup_entity_history(entity_type, entity_id, min_occurrences=min_occurrences)
        except ValueError as exc:
            result = {"status": "erreur", "error": str(exc)}

        result = dict(result)
        result["entity_type"] = entity_type
        result["entity_id"] = entity_id
        results.append(result)

    return results
