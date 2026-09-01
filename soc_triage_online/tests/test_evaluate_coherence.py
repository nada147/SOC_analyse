"""
Tests for the evaluate_coherence node and its deterministic decide_action mapping.

1. test_decide_action_thresholds -- pure unit check, no network call: graph.decision_thresholds
   .decide_action() at and around both band boundaries.
2. test_evaluate_coherence_integration -- runs the full graph (investigate -> evaluate_coherence)
   on 2 known alerts with different profiles (strong/consistent entity history vs. mostly
   "jamais_vu" / weak signal, same AlertIds used throughout manual testing in this project --
   see tests/test_investigation_agent.py and run_agent.py usage examples), and prints
   confidence_score / justification / decided_action for each.
3. THE important check, run as part of #2: while the graph runs, every `messages` list actually
   sent to call_groq is recorded (by temporarily wrapping graph.nodes.call_groq), and asserted
   to show that evaluate_coherence's single call shares NO message (exact role+content pair)
   with any of investigate's calls for the same alert. This is what "fresh context" in
   evaluate_coherence's docstring actually means -- if this assertion ever failed silently, the
   evaluator would effectively be grading its own work, defeating the whole point of the node.

Plain script, no test framework required: run with
`python -m soc_triage_online.tests.test_evaluate_coherence`.
"""

import copy
import json
import logging
import time

from soc_triage_online.config.settings import ALERTS_DATASET_FILE
from soc_triage_online.graph import nodes as nodes_module
from soc_triage_online.graph.decision_thresholds import (
    COHERENCE_THRESHOLD_COMPLEMENT,
    COHERENCE_THRESHOLD_VALIDATE,
    decide_action,
)
from soc_triage_online.graph.graph import run_investigation

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Same fixed 9-alert sample (data/alerts/alerts_with_evidence.json) already used throughout
# manual testing in this project. Picked for contrasting profiles, not for their IncidentGrade
# (evaluate_coherence judges REASONING quality, it never sees or predicts IncidentGrade):
ALERT_ID_STRONG_HISTORY = 378946   # account tp_rate=1.0, ip tp_rate=0.996 -- strong, consistent
ALERT_ID_WEAK_HISTORY = 131719     # most entities "jamais_vu" -- thin signal, little to reason on

SLEEP_BETWEEN_ALERTS_SECONDS = 25  # each alert can cost several thousand tokens (8000 TPM cap)


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMessage(content)


class _FakeResponse:
    """Minimal stand-in for a Groq ChatCompletion response -- only what evaluate_coherence
    actually reads (response.choices[0].message.content)."""
    def __init__(self, content):
        self.choices = [_FakeChoice(content)]


def _fake_call_groq_returning(content):
    def _fake(messages, tools=None):
        return _FakeResponse(content)
    return _fake


def test_evaluate_coherence_handles_malformed_response():
    """
    evaluate_coherence must never raise, and must never return an optimistic score, when Groq's
    response content isn't the expected JSON object. Mocks call_groq (no network call) with two
    kinds of malformed content: free text, and JSON missing the required confidence_score field.
    Checks against the code's OWN fallback constant (nodes_module._PARSE_FAILURE_JUSTIFICATION)
    rather than a hardcoded guess, so this verifies the real fallback path was taken, not just a
    string that happens to match today.
    """
    original = nodes_module.call_groq
    try:
        cases = [
            ("texte libre non JSON", "Ce rapport a l'air correct, je dirais 0.9."),
            ("JSON incomplet (champ manquant)", json.dumps({"justification": "manque confidence_score"})),
        ]
        for label, bad_content in cases:
            nodes_module.call_groq = _fake_call_groq_returning(bad_content)
            result = nodes_module.evaluate_coherence({"final_summary": "un resume quelconque"})

            assert result["confidence_score"] == 0.0, (
                "%s : attendu confidence_score=0.0 (repli prudent), obtenu %r"
                % (label, result["confidence_score"])
            )
            assert result["coherence_justification"] == nodes_module._PARSE_FAILURE_JUSTIFICATION, (
                "%s : la justification de repli ne correspond pas a nodes_module._PARSE_FAILURE_JUSTIFICATION, "
                "obtenu %r" % (label, result["coherence_justification"])
            )
            assert result["decided_action"] == decide_action(0.0), (
                "%s : decided_action incoherent avec confidence_score=0.0" % label
            )
            logger.info("OK (%s) : repli correct, aucune exception, score=0.0", label)
    finally:
        nodes_module.call_groq = original

    print("test_evaluate_coherence_handles_malformed_response : OK (%d cas verifies, aucun appel reseau)"
          % len(cases))


def test_decide_action_thresholds():
    """Unit check, no network call: decide_action() at and around both boundaries."""
    cases = [
        (0.9, "valider"),
        (0.5, "complement"),
        (0.2, "escalader"),
        (COHERENCE_THRESHOLD_VALIDATE, "valider"),       # exactly 0.75 -> higher band (inclusive)
        (COHERENCE_THRESHOLD_COMPLEMENT, "complement"),  # exactly 0.4 -> higher band (inclusive)
    ]
    for score, expected in cases:
        actual = decide_action(score)
        assert actual == expected, "decide_action(%r) = %r, attendu %r" % (score, actual, expected)
        logger.info("decide_action(%.2f) = %r (OK)", score, actual)
    print("test_decide_action_thresholds : OK (%d cas verifies)" % len(cases))


def _load_alert(alert_id):
    with open(ALERTS_DATASET_FILE, "r", encoding="utf-8") as f:
        alerts = json.load(f)["alerts"]
    matches = [a for a in alerts if a["AlertId"] == alert_id]
    if not matches:
        raise LookupError(
            "AlertId=%s introuvable dans %s -- relance data_prep.build_alerts_dataset si le "
            "fichier a change depuis." % (alert_id, ALERTS_DATASET_FILE)
        )
    return matches[0]


def _alert_data_from_evidence(alert):
    # Reuses run_agent.py's own aggregation helpers (rather than duplicating the logic a third
    # time) so this test feeds the agent exactly what `python -m soc_triage_online.run_agent`
    # would for the same AlertId. Imported lazily to keep this test's own import graph minimal.
    from soc_triage_online.run_agent import _alert_to_alert_data, _detect_sentinels
    sentinels = _detect_sentinels()
    return _alert_to_alert_data(alert, sentinels)


class _CallRecorder:
    """
    Wraps nodes.call_groq to snapshot every `messages` list actually sent to Groq, without
    changing behavior (still delegates to the real call_groq and returns its result).

    Snapshots MUST be deep copies, not references: investigate() builds one `messages` list and
    keeps mutating/appending to that SAME object across its tool-use loop, so a shallow
    reference captured "at call time" would, by the time we inspect it later, show the final,
    fully-grown conversation for every earlier call too -- silently hiding exactly the kind of
    context leak this check exists to catch.
    """

    def __init__(self, real_call_groq):
        self._real_call_groq = real_call_groq
        self.calls = []

    def __call__(self, messages, tools=None):
        self.calls.append(copy.deepcopy(messages))
        return self._real_call_groq(messages, tools=tools)


def _run_with_recording(alert_data):
    recorder = _CallRecorder(nodes_module.call_groq)
    original = nodes_module.call_groq
    nodes_module.call_groq = recorder
    try:
        result = run_investigation(alert_data)
    finally:
        nodes_module.call_groq = original  # always restore, even if run_investigation raises
    return result, recorder.calls


def _assert_no_message_overlap(all_calls):
    """
    The core check: evaluate_coherence's single Groq call must share no exact (role, content)
    message with any of investigate's calls for the same run. Distinguishing the two by which
    system prompt each call's first message carries (EVALUATOR_SYSTEM_PROMPT vs SYSTEM_PROMPT)
    is robust to investigate() looping an arbitrary number of times.
    """
    evaluator_calls = [
        c for c in all_calls if c and c[0].get("content") == nodes_module.EVALUATOR_SYSTEM_PROMPT
    ]
    investigate_calls = [
        c for c in all_calls if c and c[0].get("content") == nodes_module.SYSTEM_PROMPT
    ]

    assert len(evaluator_calls) == 1, (
        "evaluate_coherence doit appeler Groq exactement une fois, %d appel(s) trouve(s)"
        % len(evaluator_calls)
    )
    assert investigate_calls, "aucun appel investigate() detecte -- l'enregistrement a echoue"

    evaluator_messages = evaluator_calls[0]
    assert len(evaluator_messages) == 2, (
        "evaluate_coherence doit envoyer exactement 2 messages (system + user), %d trouve(s) : %r"
        % (len(evaluator_messages), evaluator_messages)
    )

    investigate_messages_flat = [msg for call in investigate_calls for msg in call]
    for msg in evaluator_messages:
        assert msg not in investigate_messages_flat, (
            "FUITE DE CONTEXTE : le message %r envoye par evaluate_coherence est identique a un "
            "message de la conversation investigate() -- le contexte n'est plus frais." % msg
        )

    logger.info(
        "Aucune fuite de contexte : les %d messages de evaluate_coherence sont absents des %d "
        "message(s) cumules sur %d appel(s) investigate().",
        len(evaluator_messages), len(investigate_messages_flat), len(investigate_calls),
    )


def _run_one_alert(alert_id, label):
    alert = _load_alert(alert_id)
    alert_data = _alert_data_from_evidence(alert)

    print("\n" + "=" * 80)
    print("AlertId=%s (%s) -- true grade=%s (NON fourni a l'agent)" % (
        alert_id, label, alert["IncidentGrade"]))
    print("=" * 80)

    result, all_calls = _run_with_recording(alert_data)

    summary_preview = result["final_summary"][:200].replace("\n", " ")
    print("Resume final (extrait)   : %s..." % summary_preview)
    print("Score de confiance       : %.2f" % result["confidence_score"])
    print("Justification evaluateur : %s" % result["coherence_justification"])
    print("Action decidee           : %s" % result["decided_action"])

    _assert_no_message_overlap(all_calls)
    print("Verification anti-fuite de contexte (evaluateur vs investigate) : OK")

    return result


def test_evaluate_coherence_integration():
    _run_one_alert(ALERT_ID_STRONG_HISTORY, "historique fort/coherent")
    time.sleep(SLEEP_BETWEEN_ALERTS_SECONDS)
    _run_one_alert(ALERT_ID_WEAK_HISTORY, "signal faible / jamais_vu")


if __name__ == "__main__":
    test_decide_action_thresholds()
    test_evaluate_coherence_handles_malformed_response()
    test_evaluate_coherence_integration()
    print("\nTous les tests sont passes.")
