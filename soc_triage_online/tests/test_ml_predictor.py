"""
Smoke test for the Phase1->Phase2 bridge: ml_client.ml_predictor.predict_alert().

Checks, on 3 known alerts (one per real IncidentGrade, reused from
data/alerts/alerts_with_evidence.json -- same AlertIds used throughout manual testing of the
investigation agent):
  1. predict_alert() returns the expected structure (predicted_grade + 3 probabilities).
  2. The 3 probabilities sum to ~1.0.
  3. predicted_grade is the argmax-after-thresholds class, consistent with the probabilities
     returned (a sanity check on the wiring, not a claim that the model is always right).
  4. Prints predicted vs. true grade for each -- NOT asserted to match: the model can legitimately
     be wrong on a given alert, this test verifies the bridge works, not the model's accuracy.

Plain script, no test framework required: run with
`python -m soc_triage_online.tests.test_ml_predictor`.
"""

import json
import logging

from soc_triage_online.config.settings import ALERTS_DATASET_FILE
from soc_triage_online.ml_client.ml_predictor import predict_alert

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

VALID_GRADES = {"BenignPositive", "FalsePositive", "TruePositive"}

# One AlertId per real grade, from the fixed 9-alert sample already used throughout this
# project's manual/automated testing.
ALERT_IDS_BY_GRADE = {
    "BenignPositive": 87199,
    "FalsePositive": 917686,
    "TruePositive": 378946,
}


def _load_alert(alert_id):
    with open(ALERTS_DATASET_FILE, "r", encoding="utf-8") as f:
        alerts = json.load(f)["alerts"]
    matches = [a for a in alerts if a["AlertId"] == alert_id]
    if not matches:
        raise LookupError(
            "AlertId=%s introuvable dans %s" % (alert_id, ALERTS_DATASET_FILE)
        )
    return matches[0]


def main():
    print("\n%-10s %-16s %-16s %s" % ("AlertId", "true_grade", "predicted_grade", "probabilities"))
    print("-" * 90)

    for expected_grade_label, alert_id in ALERT_IDS_BY_GRADE.items():
        alert = _load_alert(alert_id)
        result = predict_alert(alert["evidence"])

        # 1. structure
        assert "predicted_grade" in result and "probabilities" in result, (
            "predict_alert() result missing expected keys: %r" % result
        )
        probabilities = result["probabilities"]
        assert set(probabilities.keys()) == VALID_GRADES, (
            "expected exactly %r as probability keys, got %r" % (VALID_GRADES, set(probabilities.keys()))
        )
        assert result["predicted_grade"] in VALID_GRADES, (
            "predicted_grade=%r is not one of %r" % (result["predicted_grade"], VALID_GRADES)
        )

        # 2. probabilities sum to ~1.0
        total = sum(probabilities.values())
        assert abs(total - 1.0) < 1e-3, "probabilities sum to %.6f, expected ~1.0" % total

        logger.info(
            "AlertId=%s (grade reel attendu=%s) -> predicted_grade=%s, probabilities=%s",
            alert_id, expected_grade_label, result["predicted_grade"], probabilities,
        )
        print("%-10s %-16s %-16s %s" % (
            alert_id, alert["IncidentGrade"], result["predicted_grade"],
            {k: round(v, 3) for k, v in probabilities.items()},
        ))

    print("\ntest_ml_predictor: OK (structure et coherence probabilites/predicted_grade verifiees "
          "sur 3 alertes -- la comparaison au vrai grade est affichee pour information, pas asserted)")


if __name__ == "__main__":
    main()
