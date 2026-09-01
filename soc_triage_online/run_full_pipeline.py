"""
Orchestrates BOTH phases (Phase 1 ML prediction + Phase 2 investigation agent) on one alert, and
generates the combined PDF report. Same alert-selection CLI as run_agent.py (interactive menu,
--alert-id, --grade, --random) -- reuses its loading/entity-extraction helpers BY IMPORT rather
than duplicating them, so the two scripts can never drift out of sync on how an alert_data dict
is built.

Sequential for this version (Phase 1 then Phase 2, in that order): the two predictions are
independent and could run in parallel (e.g. a thread pool) for latency -- left as a
straightforward future optimization, not needed for this version's simplicity.

Usage:
    python -m soc_triage_online.run_full_pipeline                    # interactive menu
    python -m soc_triage_online.run_full_pipeline --alert-id 378946
    python -m soc_triage_online.run_full_pipeline --grade TruePositive
    python -m soc_triage_online.run_full_pipeline --random
"""

import argparse
import logging
import random

from soc_triage_online.graph.graph import run_investigation
from soc_triage_online.ml_client.ml_predictor import predict_alert
from soc_triage_online.reports.pdf_report import generate_pdf_report
from soc_triage_online.run_agent import (
    _alert_to_alert_data,
    _detect_sentinels,
    _load_alerts,
    _print_alert_menu,
    _select_alert_interactively,
)

logging.basicConfig(level=logging.WARNING, force=True)
logger = logging.getLogger(__name__)

# An entity's tp_rate is only compared against this if its status is "ok" (see
# build_synthese) -- values below this are read as "leans benign", at/above as "leans malicious".
# Same 0.5 convention already used for the ad hoc agent-vs-truth compatibility checks earlier in
# this project (not a new threshold invented here).
_TP_RATE_TENSION_THRESHOLD = 0.5


def build_synthese(ml_result, agent_result):
    """
    Compares Phase 1's predicted_grade against the strongest entity-history signal the agent
    actually surfaced (max/min tp_rate among status="ok" entities, same heuristic already used
    ad hoc earlier in this project to sanity-check the agent), and SIGNALS whether the two phases
    point the same way or are in tension.

    Deliberately does NOT fuse the two into a new verdict: each phase's role stays distinct (ML
    scores, the agent enriches/judges coherence, a human decides) -- same principle already
    established for graph.nodes.evaluate_coherence, which judges reasoning quality, never
    reclassifies the alert.
    """
    ok_signals = [
        item
        for entry in agent_result.get("tool_calls_log") or []
        if entry.get("tool_name") == "lookup_entity_history_for_multiple"
        for item in (entry.get("result") or [])
        if isinstance(item, dict) and item.get("status") == "ok"
    ]

    predicted_grade = ml_result["predicted_grade"]
    confidence_score = agent_result.get("confidence_score", 0.0)

    if not ok_signals:
        return (
            "ML predit {} ; l'agent n'a trouve aucune entite avec historique exploitable "
            "(statut 'ok') -- pas de base de comparaison, synthese non concluante.".format(predicted_grade)
        )

    max_tp_rate = max(s["tp_rate"] for s in ok_signals)
    min_tp_rate = min(s["tp_rate"] for s in ok_signals)

    if predicted_grade == "TruePositive":
        aligned = max_tp_rate >= _TP_RATE_TENSION_THRESHOLD
        detail = "tp_rate max={:.3f} parmi les entites verifiees par l'agent".format(max_tp_rate)
    else:  # BenignPositive or FalsePositive
        aligned = min_tp_rate <= _TP_RATE_TENSION_THRESHOLD
        detail = "tp_rate min={:.3f} parmi les entites verifiees par l'agent".format(min_tp_rate)

    if aligned:
        return "COHERENT : ML predit {} et {} va dans le meme sens (confiance evaluateur={:.2f}).".format(
            predicted_grade, detail, confidence_score
        )
    return (
        "EN TENSION : ML predit {} mais {} penche dans l'autre sens -- a examiner par un "
        "analyste humain avant toute conclusion (confiance evaluateur={:.2f}).".format(
            predicted_grade, detail, confidence_score
        )
    )


def run_pipeline_for_alert(alert, sentinels):
    """Run both phases on one already-loaded alert dict. Returns the combined pipeline_result
    dict consumed by reports.pdf_report.generate_pdf_report."""
    alert_data = _alert_to_alert_data(alert, sentinels)

    logger.info("Phase 1 (ML) : prediction sur AlertId=%s...", alert["AlertId"])
    ml_result = predict_alert(alert["evidence"])

    logger.info("Phase 2 (agent) : investigation sur AlertId=%s...", alert["AlertId"])
    agent_result = run_investigation(alert_data)

    synthese = build_synthese(ml_result, agent_result)

    return {
        "alert": alert,
        "alert_data": alert_data,
        "ml_result": ml_result,
        "agent_result": agent_result,
        "synthese": synthese,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Execute les 2 phases (ML + agent) sur une alerte et genere le rapport PDF combine.")
    parser.add_argument("--list", action="store_true", help="Liste les alertes disponibles et quitte.")
    parser.add_argument("--alert-id", type=int, help="Utilise l'alerte avec cet AlertId.")
    parser.add_argument("--grade", choices=["BenignPositive", "FalsePositive", "TruePositive"],
                         help="Utilise la premiere alerte disponible de ce grade.")
    parser.add_argument("--random", action="store_true", help="Choisit une alerte au hasard.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Affiche les logs internes.")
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
            print("Aucune alerte avec AlertId=%s (--list pour voir les alertes disponibles)." % args.alert_id)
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

    print("\nExecution du pipeline complet (ML + agent) sur AlertId=%s..." % alert["AlertId"])
    pipeline_result = run_pipeline_for_alert(alert, sentinels)

    print("\nGrade predit (ML)      : %s" % pipeline_result["ml_result"]["predicted_grade"])
    print("Score de confiance     : %.2f" % pipeline_result["agent_result"].get("confidence_score", 0.0))
    print("Action decidee         : %s" % pipeline_result["agent_result"].get("decided_action"))
    print("Synthese ML <-> Agent  : %s" % pipeline_result["synthese"])
    print("Vrai IncidentGrade (verification uniquement) : %s" % alert["IncidentGrade"])

    report_path = generate_pdf_report(pipeline_result)
    print("\nRapport PDF genere : %s" % report_path)


if __name__ == "__main__":
    main()
