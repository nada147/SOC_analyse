"""
End-to-end smoke test for the investigation agent (graph.graph.run_investigation): 2 model-callable
tools (lookup_entity_history_for_multiple, lookup_multiple_techniques) plus the hardcoded COUN7ER
auto-fetch (see graph.nodes._auto_fetch_countermeasures). Loads real alerts from GUIDE_test.parquet
WITH THEIR FULL EVIDENCE SET (via data_prep.build_alerts_dataset, not just the single "Impacted"
row), aggregates every distinct entity id (account/device/ip/hash/detector) and MITRE technique
across an alert's evidences, runs each alert through the agent, and prints the tool calls + final
summary + a ground-truth COUN7ER countermeasure lookup, next to the ground-truth IncidentGrade
(which the agent never sees), for manual comparison. Also runs a pattern-based fact-vs-hypothesis
discipline check on each final summary (see _check_fact_vs_hypothesis_discipline).

Two additional checks run first, fully mocked (call_groq replaced, no network call, no Groq
quota spent): test_investigate_respects_max_iterations (the tool-use loop terminates even
against a model that never stops requesting tools) and
test_auto_fetch_countermeasures_not_triggered_without_mitre (the hardcoded COUN7ER auto-fetch
never fires when no MITRE technique was ever looked up).

Run with: python -m soc_triage_online.tests.test_investigation_agent
"""

import json
import logging
import time

import pandas as pd

from soc_triage_online.config.settings import RAW_GUIDE_TEST_PATH
from soc_triage_online.connectors.countermeasure_lookup import lookup_countermeasures_for_multiple
from soc_triage_online.data_prep.build_alerts_dataset import sample_alerts_dataset
from soc_triage_online.graph.graph import run_investigation
from soc_triage_online.rag.indexers.entity_history import (
    ENTITY_COLUMN_MAP, SENTINEL_THRESHOLD_OVERRIDES, detect_sentinel_value,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ENTITY_COLUMNS = list(ENTITY_COLUMN_MAP.values())  # AccountUpn, DeviceId, IpAddress, Sha256, DetectorId

# Stay comfortably under Groq's free-tier rate limit (~30 req/min, ~14 400/day) between alerts.
SLEEP_BETWEEN_ALERTS_SECONDS = 25  # each alert can cost several thousand tokens (8000 TPM cap)

TARGET_GRADES = ("BenignPositive", "FalsePositive", "TruePositive")

# Cap how many distinct ids of one entity_type we hand to the agent per alert -- some alerts
# have hundreds of evidence rows (e.g. one test alert has 228), and the agent's tool-call budget
# (MAX_ITERATIONS rounds) is small. Capping keeps the prompt bounded and the run fast/cheap.
MAX_IDS_PER_ENTITY_TYPE = 5


def _detect_sentinels():
    """
    Detect each entity column's sentinel ("not applicable") value from the raw parquet, same
    method as the entity_history indexer, so we don't hand the agent a placeholder id disguised
    as a real one.
    """
    df = pd.read_parquet(RAW_GUIDE_TEST_PATH, columns=ENTITY_COLUMNS)
    sentinels = {}
    for entity_type_label, col in ENTITY_COLUMN_MAP.items():
        kwargs = {}
        if entity_type_label in SENTINEL_THRESHOLD_OVERRIDES:
            kwargs["threshold"] = SENTINEL_THRESHOLD_OVERRIDES[entity_type_label]
        value, frac = detect_sentinel_value(df[col], **kwargs)
        sentinels[col] = value
        logger.info("Sentinel for %s: %r (%.1f%% of rows)", col, value, frac * 100)
    return sentinels


def _collect_ids(evidence_rows, column, sentinel_value):
    """Distinct, non-null, non-sentinel ids for one entity column across an alert's evidences."""
    ids = []
    seen = set()
    for row in evidence_rows:
        raw = row.get(column)
        if raw is None:
            continue
        try:
            value = int(raw)
        except (TypeError, ValueError):
            continue
        if sentinel_value is not None and value == sentinel_value:
            continue
        if value not in seen:
            seen.add(value)
            ids.append(value)
    return ids[:MAX_IDS_PER_ENTITY_TYPE]


def _collect_mitre_techniques(evidence_rows):
    """Every distinct MITRE technique id mentioned across an alert's evidences, ";"-joined."""
    techniques = []
    seen = set()
    for row in evidence_rows:
        raw = row.get("MitreTechniques")
        if not raw:
            continue
        for technique_id in raw.split(";"):
            technique_id = technique_id.strip()
            if technique_id and technique_id not in seen:
                seen.add(technique_id)
                techniques.append(technique_id)
    return ";".join(techniques) if techniques else None


import re

import soc_triage_online.graph.nodes as nodes_module


class _FakeFunction:
    def __init__(self, name, arguments="{}"):
        self.name = name
        self.arguments = arguments


class _FakeToolCall:
    def __init__(self, call_id, name, arguments="{}"):
        self.id = call_id
        self.function = _FakeFunction(name, arguments)


class _FakeMessage:
    def __init__(self, content, tool_calls):
        self.content = content
        self.tool_calls = tool_calls


class _FakeChoice:
    def __init__(self, message):
        self.message = message


class _FakeResponse:
    """Minimal stand-in for a Groq ChatCompletion response -- only what investigate() actually
    reads (response.choices[0].message.{content,tool_calls})."""
    def __init__(self, message):
        self.choices = [_FakeChoice(message)]


_EMPTY_ALERT_DATA = {
    "account_ids": [], "device_ids": [], "ip_ids": [], "hash_ids": [],
    "detector_ids": [], "mitre_techniques": None,
}


def test_investigate_respects_max_iterations():
    """
    Mocks call_groq (no network call) to always return a message with non-empty tool_calls --
    referencing a tool name that doesn't exist, so _execute_tool_call harmlessly logs "unknown
    tool" instead of touching real data -- simulating a model that never stops asking for tools.
    Checks that MAX_ITERATIONS is enforced by the LOOP's own logic (not by hoping the model
    eventually stops): the loop must still terminate after MAX_ITERATIONS+1 rounds (the extra
    round being the forced, tools-free final one), with a real final_summary. Bounded with an
    explicit wall-clock timeout, so a genuine infinite loop (if this were broken) fails the test
    instead of hanging forever.
    """
    import threading

    call_counter = {"n": 0}

    def _stubborn_call_groq(messages, tools=None):
        call_counter["n"] += 1
        tool_call = _FakeToolCall("call_%d" % call_counter["n"], "un_outil_qui_n_existe_pas")
        message = _FakeMessage(
            content="Je voudrais encore appeler un outil (tour %d)." % call_counter["n"],
            tool_calls=[tool_call],
        )
        return _FakeResponse(message)

    original = nodes_module.call_groq
    nodes_module.call_groq = _stubborn_call_groq

    result_holder, error_holder = {}, {}

    def _run():
        try:
            result_holder["result"] = nodes_module.investigate({"alert_data": _EMPTY_ALERT_DATA})
        except Exception as exc:
            error_holder["error"] = exc

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    thread.join(timeout=10)

    nodes_module.call_groq = original  # restore regardless of outcome

    assert not thread.is_alive(), (
        "investigate() n'est pas revenu en moins de 10s -- MAX_ITERATIONS n'est pas respecte, "
        "on dirait une vraie boucle infinie face au mock 's'entete'"
    )
    assert "error" not in error_holder, "investigate() a leve une exception: %r" % error_holder.get("error")

    result = result_holder["result"]
    expected_rounds = nodes_module.MAX_ITERATIONS + 1
    assert result["iteration_count"] == expected_rounds, (
        "attendu exactement %d tour(s) (MAX_ITERATIONS + 1 pour le tour final force sans outils), "
        "obtenu %d" % (expected_rounds, result["iteration_count"])
    )
    assert call_counter["n"] == expected_rounds, (
        "attendu %d appel(s) a call_groq, obtenu %d" % (expected_rounds, call_counter["n"])
    )
    assert result["final_summary"], "attendu un final_summary non vide meme si le modele a insiste pour des outils"
    logger.info(
        "OK: investigate() s'est arrete apres %d tour(s) (MAX_ITERATIONS=%d) malgre un modele qui "
        "ne cesse jamais de demander des outils; final_summary non vide.",
        result["iteration_count"], nodes_module.MAX_ITERATIONS,
    )
    print("test_investigate_respects_max_iterations : OK (aucun appel reseau, %d appel(s) simules)"
          % call_counter["n"])


def test_auto_fetch_countermeasures_not_triggered_without_mitre():
    """
    With an alert that has no MITRE techniques, the model should never call
    lookup_multiple_techniques, so found_technique_ids stays empty and
    _auto_fetch_countermeasures's gate (`if found_technique_ids:` in graph.nodes.investigate())
    is never entered. Mocked (no network call) for a fast, deterministic check of this exact
    code path, rather than hoping a real run happens to behave.
    """
    call_counter = {"n": 0}

    def _fake_call_groq(messages, tools=None):
        call_counter["n"] += 1
        if call_counter["n"] == 1:
            # Round 1: model asks for *some* tool, but never lookup_multiple_techniques.
            tool_call = _FakeToolCall("call_1", "un_outil_qui_n_existe_pas")
            message = _FakeMessage(content="", tool_calls=[tool_call])
        else:
            # Round 2: model concludes, no more tool_calls.
            message = _FakeMessage(
                content="Resume factuel : aucune entite ni technique MITRE sur cette alerte.",
                tool_calls=None,
            )
        return _FakeResponse(message)

    original = nodes_module.call_groq
    nodes_module.call_groq = _fake_call_groq
    try:
        result = nodes_module.investigate({"alert_data": _EMPTY_ALERT_DATA})
    finally:
        nodes_module.call_groq = original

    auto_triggered = [entry for entry in result["tool_calls_log"] if entry.get("auto_triggered")]
    assert not auto_triggered, (
        "_auto_fetch_countermeasures a ete declenche (%d entree(s)) alors qu'aucune technique "
        "MITRE n'a jamais ete recherchee -- trouve : %r" % (len(auto_triggered), auto_triggered)
    )
    logger.info(
        "OK: aucune alerte sans technique MITRE n'a declenche _auto_fetch_countermeasures "
        "(tool_calls_log=%d entree(s), aucune auto_triggered=True)", len(result["tool_calls_log"]),
    )
    print("test_auto_fetch_countermeasures_not_triggered_without_mitre : OK (aucun appel reseau)")


# Simple pattern-based guard (not semantic analysis): whenever the final summary claims
# something about privilege/admin status -- exactly the kind of unverifiable inference no
# available tool confirms (entity_history has no privilege/role field) -- it must carry a
# hedge marker nearby. Case observed on AlertId=378946 before graph.nodes.SYSTEM_PROMPT rule 5
# existed: "Reinitialiser les comptes administratifs globaux/domaines est pertinent", stated as
# fact with no hedge at all.
_PRIVILEGE_CLAIM_RE = re.compile(r"admin\w*|privil[ée]g\w*", re.IGNORECASE)
_HEDGE_MARKER_RE = re.compile(
    r"hypoth[eè]se|non v[ée]rifi|non confirm|non disponible|si ce compte|si le compte|si cette entit[ée]",
    re.IGNORECASE,
)
_HEDGE_PROXIMITY_WINDOW = 160  # chars of context searched around each privilege/admin mention


def _check_fact_vs_hypothesis_discipline(summary, alert_id):
    """
    Pattern search (deliberately not semantic): for every admin/privilege mention in the final
    summary, look for a hedge marker within _HEDGE_PROXIMITY_WINDOW chars on either side. Logs a
    warning (does not fail the test) if a mention has no nearby hedge -- an LLM's adherence to a
    prompt rule isn't 100% deterministic, but the signal must stay visible.
    """
    unhedged = []
    for match in _PRIVILEGE_CLAIM_RE.finditer(summary):
        start = max(0, match.start() - _HEDGE_PROXIMITY_WINDOW)
        end = min(len(summary), match.end() + _HEDGE_PROXIMITY_WINDOW)
        window = summary[start:end]
        if not _HEDGE_MARKER_RE.search(window):
            unhedged.append(summary[max(0, match.start() - 40):match.end() + 40].replace("\n", " "))

    if unhedged:
        logger.warning(
            "AlertId=%s: %d mention(s) admin/privilege SANS marqueur d'hypothese a proximite "
            "(regle 5 du prompt systeme non suivie sur ce run) -- extraits: %s",
            alert_id, len(unhedged), unhedged,
        )
    elif _PRIVILEGE_CLAIM_RE.search(summary):
        logger.info(
            "AlertId=%s: mention(s) admin/privilege trouvee(s), toutes accompagnees d'un "
            "marqueur d'hypothese a proximite -- regle 5 respectee.", alert_id,
        )
    return unhedged


def _alert_to_alert_data(alert, sentinels):
    """Aggregate every evidence row of one alert into the agent's multi-entity alert_data dict."""
    evidence_rows = alert["evidence"]
    return {
        "account_ids": _collect_ids(evidence_rows, "AccountUpn", sentinels.get("AccountUpn")),
        "device_ids": _collect_ids(evidence_rows, "DeviceId", sentinels.get("DeviceId")),
        "ip_ids": _collect_ids(evidence_rows, "IpAddress", sentinels.get("IpAddress")),
        "hash_ids": _collect_ids(evidence_rows, "Sha256", sentinels.get("Sha256")),
        "detector_ids": _collect_ids(evidence_rows, "DetectorId", sentinels.get("DetectorId")),
        "mitre_techniques": _collect_mitre_techniques(evidence_rows),
    }


def main():
    logger.info("Loading alerts (with full evidence) from %s", RAW_GUIDE_TEST_PATH)
    alerts = sample_alerts_dataset(raw_path=RAW_GUIDE_TEST_PATH, alerts_per_grade=1, grades=TARGET_GRADES)
    sentinels = _detect_sentinels()

    total_tool_calls = 0
    start_time = time.time()

    for i, alert in enumerate(alerts):
        alert_data = _alert_to_alert_data(alert, sentinels)
        true_grade = alert["IncidentGrade"]

        print("\n" + "=" * 80)
        print("Alert %d/%d -- OrgId=%s IncidentId=%s AlertId=%s (%d evidence rows)" % (
            i + 1, len(alerts), alert["OrgId"], alert["IncidentId"], alert["AlertId"], len(alert["evidence"])))
        print("alert_data (given to the agent):", json.dumps(alert_data, default=str))

        # Ground-truth COUN7ER lookup for this alert's techniques, independent of whether the
        # agent itself called the countermeasure tool (its tool-call budget may run out on
        # entity_history calls first) -- always shown explicitly, never silently skipped.
        print("\nCOUN7ER countermeasures for this alert's MITRE techniques (ground-truth lookup):")
        if alert_data["mitre_techniques"]:
            countermeasures_by_technique = lookup_countermeasures_for_multiple(alert_data["mitre_techniques"])
            for technique_id, countermeasures in countermeasures_by_technique.items():
                if countermeasures:
                    print("  %s -> %d countermeasure(s): %s" % (
                        technique_id, len(countermeasures),
                        ", ".join("%s (%s)" % (cm["countermeasure_id"], cm["name"]) for cm in countermeasures),
                    ))
                else:
                    print("  %s -> AUCUNE contre-mesure COUN7ER connue" % technique_id)
        else:
            print("  n/a (aucune technique MITRE sur cette alerte)")

        result = run_investigation(alert_data)

        print("\nTool calls (%d):" % len(result["tool_calls_log"]))
        for entry in result["tool_calls_log"]:
            print("  - %s(%s) -> %s" % (entry["tool_name"], entry["arguments"], entry["result"]))
        total_tool_calls += len(result["tool_calls_log"])

        print("\nFinal summary (agent, %d iteration(s)):\n%s" % (result["iteration_count"], result["final_summary"]))
        print("\nTrue IncidentGrade (NOT shown to the agent): %s" % true_grade)

        _check_fact_vs_hypothesis_discipline(result["final_summary"], alert["AlertId"])

        if i < len(alerts) - 1:
            time.sleep(SLEEP_BETWEEN_ALERTS_SECONDS)

    elapsed = time.time() - start_time
    print("\n" + "=" * 80)
    print("Total tool calls across %d alert(s): %d" % (len(alerts), total_tool_calls))
    print("Total elapsed time: %.1fs" % elapsed)


if __name__ == "__main__":
    test_investigate_respects_max_iterations()
    test_auto_fetch_countermeasures_not_triggered_without_mitre()
    main()
