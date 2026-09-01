"""
Interactive/CLI entry point to run the investigation agent on ONE real alert of your choice and
print a clean, human-readable investigation report -- for manually trying out the agent, as
opposed to tests/test_investigation_agent.py's automated 3-alert regression check.

Usage:
    python -m soc_triage_online.run_agent                        # interactive menu
    python -m soc_triage_online.run_agent --list                  # list available alerts
    python -m soc_triage_online.run_agent --alert-id 378946        # run one specific alert
    python -m soc_triage_online.run_agent --grade TruePositive     # first alert of that grade
    python -m soc_triage_online.run_agent --random                 # pick one at random
    python -m soc_triage_online.run_agent --random --save report.txt   # also save the report
    python -m soc_triage_online.run_agent --random -v               # show the agent's internal logs
"""

import argparse
import json
import logging
import os
import random

import pandas as pd

from soc_triage_online.config.settings import ALERTS_DATASET_FILE, RAW_GUIDE_TEST_PATH
from soc_triage_online.connectors.countermeasure_lookup import lookup_countermeasures_for_multiple
from soc_triage_online.connectors.mitre_lookup import lookup_multiple_techniques
from soc_triage_online.data_prep.build_alerts_dataset import sample_alerts_dataset, save_alerts_dataset
from soc_triage_online.graph.graph import run_investigation
from soc_triage_online.rag.indexers.entity_history import (
    ENTITY_COLUMN_MAP, SENTINEL_THRESHOLD_OVERRIDES, detect_sentinel_value,
)

# Quiet by default so the report isn't buried in internal step-by-step logs -- pass -v to see
# them (this overrides the INFO-level basicConfig() calls done by the modules imported above,
# force=True is needed since the first basicConfig() call in a process normally "wins").
logging.basicConfig(level=logging.WARNING, force=True)
logger = logging.getLogger(__name__)

ENTITY_COLUMNS = list(ENTITY_COLUMN_MAP.values())  # AccountUpn, DeviceId, IpAddress, Sha256, DetectorId

# Same cap as tests/test_investigation_agent.py -- keeps the prompt bounded on alerts with many
# evidence rows (one GUIDE_test alert has 228).
MAX_IDS_PER_ENTITY_TYPE = 5


def _load_alerts():
    """Load the exported alerts_with_evidence.json, building a fresh sample if it's missing."""
    if not os.path.exists(ALERTS_DATASET_FILE):
        logger.warning("%s not found -- building a fresh sample (3 alerts per grade)...", ALERTS_DATASET_FILE)
        alerts = sample_alerts_dataset(raw_path=RAW_GUIDE_TEST_PATH)
        save_alerts_dataset(alerts, source_file=RAW_GUIDE_TEST_PATH)

    with open(ALERTS_DATASET_FILE, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload["alerts"]


def _detect_sentinels():
    """
    Detect each entity column's sentinel ("not applicable") value, same method used throughout
    this project, so we don't hand the agent a placeholder id disguised as a real one. Applies
    the same per-entity-type threshold overrides as the entity_history indexer (e.g. DetectorId
    has none disabled -- see SENTINEL_THRESHOLD_OVERRIDES) so the two stay consistent.
    """
    df = pd.read_parquet(RAW_GUIDE_TEST_PATH, columns=ENTITY_COLUMNS)
    sentinels = {}
    for entity_type_label, col in ENTITY_COLUMN_MAP.items():
        kwargs = {}
        if entity_type_label in SENTINEL_THRESHOLD_OVERRIDES:
            kwargs["threshold"] = SENTINEL_THRESHOLD_OVERRIDES[entity_type_label]
        sentinels[col] = detect_sentinel_value(df[col], **kwargs)[0]
    return sentinels


def _collect_ids(evidence_rows, column, sentinel_value):
    """Distinct, non-null, non-sentinel ids for one entity column across an alert's evidences."""
    ids, seen = [], set()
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
    techniques, seen = [], set()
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


def _print_alert_menu(alerts):
    print("\nAlertes disponibles (issues de %s) :" % ALERTS_DATASET_FILE)
    for i, alert in enumerate(alerts):
        print("  [%d] AlertId=%s | IncidentId=%s | %d evidence(s)" % (
            i, alert["AlertId"], alert["IncidentId"], len(alert["evidence"])))


def _select_alert_interactively(alerts):
    _print_alert_menu(alerts)
    while True:
        choice = input("\nChoisis un numero d'alerte (ou 'q' pour quitter) : ").strip()
        if choice.lower() == "q":
            raise SystemExit(0)
        if choice.isdigit() and 0 <= int(choice) < len(alerts):
            return alerts[int(choice)]
        print("Choix invalide, reessaie.")


def build_report(alert, alert_data, result):
    """Format a clean, human-readable investigation report from one agent run."""
    lines = []
    lines.append("=" * 78)
    lines.append("RAPPORT D'INVESTIGATION SOC")
    lines.append("=" * 78)
    lines.append("Alerte : OrgId=%s | IncidentId=%s | AlertId=%s" % (
        alert["OrgId"], alert["IncidentId"], alert["AlertId"]))
    lines.append("Evidences agregees pour cette alerte : %d" % len(alert["evidence"]))
    lines.append("")
    lines.append("Entites soumises a l'agent :")
    lines.append("  comptes (AccountUpn) : %s" % (alert_data["account_ids"] or "aucun"))
    lines.append("  devices (DeviceId)   : %s" % (alert_data["device_ids"] or "aucun"))
    lines.append("  IPs (IpAddress)      : %s" % (alert_data["ip_ids"] or "aucun"))
    lines.append("  hashes (Sha256)      : %s" % (alert_data["hash_ids"] or "aucun"))
    lines.append("  detecteurs (DetectorId) : %s" % (alert_data["detector_ids"] or "aucun"))
    lines.append("  techniques MITRE     : %s" % (alert_data["mitre_techniques"] or "aucune"))

    lines.append("")
    lines.append("-" * 78)
    lines.append("CE QUE L'AGENT A REELLEMENT VERIFIE (%d appel(s) d'outil, %d iteration(s))" % (
        len(result["tool_calls_log"]), result["iteration_count"]))
    lines.append("-" * 78)
    if not result["tool_calls_log"]:
        lines.append("(aucun outil appele)")
    for entry in result["tool_calls_log"]:
        lines.append("- %s(%s)" % (entry["tool_name"], entry["arguments"]))
        lines.append("    -> %s" % entry["result"])

    lines.append("")
    lines.append("-" * 78)
    lines.append("TECHNIQUES MITRE DE CETTE ALERTE (lookup independant, que l'agent les ait")
    lines.append("consultees ou non)")
    lines.append("-" * 78)
    if alert_data["mitre_techniques"]:
        techniques = lookup_multiple_techniques(alert_data["mitre_techniques"])
        found_ids = {t["technique_id"] for t in techniques}
        for technique in techniques:
            lines.append("%s -- %s" % (technique["technique_id"], technique["name"]))
        for missing_id in alert_data["mitre_techniques"].split(";"):
            if missing_id.strip().upper() not in found_ids:
                lines.append("%s -- inconnue de mitre_techniques.parquet" % missing_id.strip())
    else:
        lines.append("n/a (aucune technique MITRE sur cette alerte)")

    lines.append("")
    lines.append("-" * 78)
    lines.append("CONTRE-MESURES CISA COUN7ER DISPONIBLES (lookup independant ; fournies TEL")
    lines.append("QUEL par CISA, SANS GARANTIE -- a valider par un analyste avant toute action)")
    lines.append("-" * 78)
    if alert_data["mitre_techniques"]:
        by_technique = lookup_countermeasures_for_multiple(alert_data["mitre_techniques"])
        for technique_id, countermeasures in by_technique.items():
            if countermeasures:
                lines.append("%s -> %d contre-mesure(s) :" % (technique_id, len(countermeasures)))
                for cm in countermeasures:
                    lines.append("    - %s: %s" % (cm["countermeasure_id"], cm["name"]))
            else:
                lines.append("%s -> aucune contre-mesure COUN7ER connue" % technique_id)
    else:
        lines.append("n/a (aucune technique MITRE sur cette alerte)")

    lines.append("")
    lines.append("-" * 78)
    lines.append("RESUME DE L'AGENT (analyse factuelle -- PAS un verdict)")
    lines.append("-" * 78)
    lines.append(result["final_summary"])

    lines.append("")
    lines.append("-" * 78)
    lines.append("EVALUATION DE COHERENCE (evaluateur independant, contexte Groq entierement")
    lines.append("frais -- ne sait pas qu'il evalue ce rapport en particulier)")
    lines.append("-" * 78)
    lines.append("Score de confiance : %.2f" % result["confidence_score"])
    lines.append("Justification      : %s" % result["coherence_justification"])
    lines.append("Action decidee     : %s (mapping deterministe, pas de LLM -- voir "
                  "graph.decision_thresholds.decide_action)" % result["decided_action"])

    lines.append("")
    lines.append("-" * 78)
    lines.append("POUR VERIFICATION UNIQUEMENT (info JAMAIS fournie a l'agent)")
    lines.append("-" * 78)
    lines.append("Vrai IncidentGrade : %s" % alert["IncidentGrade"])
    lines.append("=" * 78)

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Run the investigation agent on one real alert and print an investigation report.")
    parser.add_argument("--list", action="store_true", help="List available alerts and exit.")
    parser.add_argument("--alert-id", type=int, help="Run the alert with this AlertId.")
    parser.add_argument("--grade", choices=["BenignPositive", "FalsePositive", "TruePositive"],
                         help="Run the first available alert of this IncidentGrade.")
    parser.add_argument("--random", action="store_true", help="Run a random alert.")
    parser.add_argument("--save", metavar="PATH", help="Also save the report to this file.")
    parser.add_argument("-v", "--verbose", action="store_true",
                         help="Show the agent's internal step-by-step logs (tool calls, quota, ...).")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.INFO)

    alerts = _load_alerts()

    if args.list:
        _print_alert_menu(alerts)
        return

    if args.alert_id is not None:
        matches = [a for a in alerts if a["AlertId"] == args.alert_id]
        if not matches:
            print("Aucune alerte avec AlertId=%s dans le jeu de donnees charge (--list pour voir "
                  "les alertes disponibles)." % args.alert_id)
            return
        alert = matches[0]
    elif args.grade:
        matches = [a for a in alerts if a["IncidentGrade"] == args.grade]
        if not matches:
            print("Aucune alerte de grade %s dans le jeu de donnees charge." % args.grade)
            return
        alert = matches[0]
    elif args.random:
        alert = random.choice(alerts)
    else:
        alert = _select_alert_interactively(alerts)

    sentinels = _detect_sentinels()
    alert_data = _alert_to_alert_data(alert, sentinels)

    print("\nInvestigation en cours (AlertId=%s)..." % alert["AlertId"])
    result = run_investigation(alert_data)

    report = build_report(alert, alert_data, result)
    print("\n" + report)

    if args.save:
        save_dir = os.path.dirname(args.save)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        with open(args.save, "w", encoding="utf-8") as f:
            f.write(report)
        print("\nRapport sauvegarde dans %s" % args.save)


if __name__ == "__main__":
    main()
