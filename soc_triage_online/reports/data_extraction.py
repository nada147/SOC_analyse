"""
Pulls structured table rows straight out of a pipeline_result's tool_calls_log (and technique
lookups embedded in it) -- NEVER out of the LLM's markdown prose (final_summary). The data these
functions return existed as plain Python dicts/lists BEFORE the LLM ever turned any of it into
text; reports.pdf_report renders real PDF tables from these, and only falls back to (cleaned-up)
LLM prose for the parts that are genuinely free-form reasoning (the agent's narrative, the
coherence justification, the countermeasure selection/justification).

Also holds the small "best-effort markdown cleanup" helpers used for that remaining prose --
deliberately not a full markdown parser (see clean_llm_prose/parse_bold_segments docstrings).
"""

import re


def _entries_for_tool(tool_calls_log, tool_name, auto_triggered=None):
    """All tool_calls_log entries matching tool_name (and auto_triggered, if given)."""
    entries = [e for e in (tool_calls_log or []) if e.get("tool_name") == tool_name]
    if auto_triggered is not None:
        entries = [e for e in entries if bool(e.get("auto_triggered")) == auto_triggered]
    return entries


def _fmt_tp_rate(item):
    if item.get("status") != "ok" or item.get("tp_rate") is None:
        return "-"
    return "{:.1f}%".format(float(item["tp_rate"]) * 100)


def _fmt_occurrences(item):
    value = item.get("total_occurrences")
    return "-" if value is None else str(value)


def _fmt_last_seen(item):
    value = item.get("last_seen_timestamp")
    if not value:
        return "-"
    # Timestamps come through as pandas Timestamp objects (JSON-serialized as str by the time
    # they reach a log/API boundary) or plain strings -- str() + a light trim covers both without
    # importing pandas here just for this.
    return str(value)[:19]


def extract_entity_table(tool_calls_log):
    """
    :return: list of dicts {entity_id, entity_type, status, total_occurrences, tp_rate,
        last_seen, most_common_category} -- one row per entity ever looked up via
        lookup_entity_history_for_multiple, across every call in the log (batched into one call
        in normal operation, but this doesn't assume that). Empty list if the tool was never
        called (e.g. no entities on the alert).
    """
    rows = []
    seen_keys = set()
    for entry in _entries_for_tool(tool_calls_log, "lookup_entity_history_for_multiple"):
        for item in entry.get("result") or []:
            if not isinstance(item, dict):
                continue
            key = (item.get("entity_type"), item.get("entity_id"))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            rows.append({
                "entity_id": item.get("entity_id"),
                "entity_type": item.get("entity_type"),
                "status": item.get("status", "-"),
                "total_occurrences": _fmt_occurrences(item),
                "tp_rate": _fmt_tp_rate(item),
                "last_seen": _fmt_last_seen(item),
                "most_common_category": item.get("most_common_category") or "-",
            })
    return rows


def extract_mitre_table(tool_calls_log):
    """
    :return: list of dicts {technique_id, name, tactics, description} -- one row per technique
        returned by lookup_multiple_techniques. Empty list if never called (no MITRE techniques
        on the alert).
    """
    rows = []
    seen_ids = set()
    for entry in _entries_for_tool(tool_calls_log, "lookup_multiple_techniques"):
        for item in entry.get("result") or []:
            if not isinstance(item, dict):
                continue
            technique_id = item.get("technique_id")
            if technique_id in seen_ids:
                continue
            seen_ids.add(technique_id)
            # tactics comes back as a numpy array from mitre_lookup.py (parquet-backed), not a
            # plain list -- `array or []` raises ValueError (truth value of a multi-element array
            # is ambiguous), so length/emptiness is never tested on it directly here.
            tactics = item.get("tactics")
            if tactics is None:
                tactics_str = "-"
            elif isinstance(tactics, str):
                tactics_str = tactics
            else:
                tactics_str = ", ".join(str(t) for t in tactics) or "-"
            description = str(item.get("description") or "")
            if len(description) > 220:
                description = description[:217] + "..."
            rows.append({
                "technique_id": technique_id,
                "name": item.get("name") or "-",
                "tactics": tactics_str or "-",
                "description": description or "-",
            })
    return rows


def extract_countermeasures_table(tool_calls_log):
    """
    :return: list of dicts {technique_id, countermeasure_id, name} -- the RAW countermeasures
        COUN7ER returned for every technique found (the hardcoded auto-fetch, see
        graph.nodes._auto_fetch_countermeasures), WITHOUT the LLM's selection/prioritization --
        that stays in the free-form text section (see reports.pdf_report). Empty list if the
        auto-fetch never fired (no MITRE techniques on the alert).
    """
    rows = []
    for entry in _entries_for_tool(tool_calls_log, "lookup_countermeasures_for_multiple", auto_triggered=True):
        result = entry.get("result") or {}
        for technique_id, countermeasures in result.items():
            for cm in countermeasures or []:
                if not isinstance(cm, dict):
                    continue
                rows.append({
                    "technique_id": technique_id,
                    "countermeasure_id": cm.get("countermeasure_id") or "-",
                    "name": cm.get("name") or "-",
                })
    return rows


# ---------------------------------------------------------------------------------------------
# Best-effort markdown cleanup for the prose that DOES stay free-form (agent narrative,
# countermeasure selection/justification, coherence justification). Deliberately not a real
# markdown parser -- just enough to (a) drop table/heading syntax that's now redundant with the
# real PDF tables above, and (b) turn **bold** into actual bold runs instead of literal asterisks.
# ---------------------------------------------------------------------------------------------

_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?[\s:|-]+\|?\s*$")
_HEADING_RE = re.compile(r"^\s*#{1,6}\s*")


def clean_llm_prose(text):
    """
    Drops markdown table rows (redundant with the real tables built from tool_calls_log) and
    heading markers (redundant with our own section titles) from LLM-generated text. Leaves
    **bold**/*emphasis* markers in place -- see parse_bold_segments for those.
    """
    if not text:
        return ""
    kept_lines = []
    for line in text.splitlines():
        if _TABLE_LINE_RE.match(line) or _TABLE_SEPARATOR_RE.match(line):
            continue
        kept_lines.append(_HEADING_RE.sub("", line))
    # Collapse runs of blank lines left behind by dropped table blocks.
    cleaned = "\n".join(kept_lines)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


_BOLD_SPLIT_RE = re.compile(r"(\*\*[^*]+\*\*)")


def parse_bold_segments(text):
    """
    Split text on **bold** spans (and strip stray single '*' emphasis markers, rendered plain --
    a second visual weight isn't worth a second markdown pass here) into a list of
    (segment_text, is_bold) tuples, in order, ready to be fed to consecutive pdf.write() calls
    with the font toggled between segments.
    """
    segments = []
    for part in _BOLD_SPLIT_RE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            segments.append((part[2:-2], True))
        else:
            segments.append((part.replace("*", ""), False))
    return segments
