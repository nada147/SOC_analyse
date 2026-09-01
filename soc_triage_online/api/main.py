"""
FastAPI surface for external orchestration (n8n): resolve an alert_id against the fixed sample
dataset (data/alerts/alerts_with_evidence.json, same loader run_agent.py/run_full_pipeline.py
use -- imported, not duplicated), then run either phase independently or both + PDF generation
in one call.

/predict and /investigate are meant to be callable as two SEPARATE, VISIBLE blocks from an n8n
workflow (potentially in parallel, since they're independent) -- /full_pipeline exists for the
simple "just run everything" case, but deliberately calls the exact same
run_full_pipeline.run_pipeline_for_alert()/build_synthese()/generate_pdf_report() functions the
CLI (run_full_pipeline.py) uses, so the two entry points can never diverge.

MUST be run from the repository root (needed for ml_client's SOC.* imports -- see
ml_client/ml_predictor.py's docstring):
    uvicorn soc_triage_online.api.main:app --host 127.0.0.1 --port 8000
"""

import logging
import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from soc_triage_online.config.settings import REPORTS_OUTPUT_DIR
from soc_triage_online.graph.graph import run_investigation
from soc_triage_online.ml_client.ml_predictor import predict_alert
from soc_triage_online.reports.pdf_report import generate_pdf_report
from soc_triage_online.run_agent import _alert_to_alert_data, _detect_sentinels, _load_alerts
from soc_triage_online.run_full_pipeline import build_synthese

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="soc_triage_online API",
    description="Pilotage des phases ML (Phase 1) et agent d'investigation (Phase 2) pour n8n.",
)


class AlertIdBody(BaseModel):
    alert_id: int


def _find_alert(alert_id):
    """Resolve alert_id against the fixed sample dataset. Raises a 404 (not an unhandled
    exception) if unknown."""
    alerts = _load_alerts()
    matches = [a for a in alerts if a["AlertId"] == alert_id]
    if not matches:
        raise HTTPException(
            status_code=404,
            detail="AlertId={} introuvable dans le jeu de donnees charge ({} alerte(s) "
            "disponible(s))".format(alert_id, len(alerts)),
        )
    return matches[0]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(body: AlertIdBody):
    """Phase 1 only: ML prediction for one alert."""
    alert = _find_alert(body.alert_id)
    return predict_alert(alert["evidence"])


@app.post("/investigate")
def investigate(body: AlertIdBody):
    """Phase 2 only: investigation agent for one alert."""
    alert = _find_alert(body.alert_id)
    sentinels = _detect_sentinels()
    alert_data = _alert_to_alert_data(alert, sentinels)
    return run_investigation(alert_data)


@app.post("/full_pipeline")
def full_pipeline(body: AlertIdBody):
    """Both phases + PDF report, in one call. See module docstring for why n8n may prefer
    calling /predict and /investigate separately (e.g. in parallel) and combining them itself --
    that path isn't implemented here, /full_pipeline always computes both itself."""
    alert = _find_alert(body.alert_id)
    sentinels = _detect_sentinels()
    alert_data = _alert_to_alert_data(alert, sentinels)

    logger.info("Phase 1 (ML) : prediction sur AlertId=%s...", alert["AlertId"])
    ml_result = predict_alert(alert["evidence"])

    logger.info("Phase 2 (agent) : investigation sur AlertId=%s...", alert["AlertId"])
    agent_result = run_investigation(alert_data)

    synthese = build_synthese(ml_result, agent_result)

    pipeline_result = {
        "alert": alert,
        "alert_data": alert_data,
        "ml_result": ml_result,
        "agent_result": agent_result,
        "synthese": synthese,
    }
    report_path = generate_pdf_report(pipeline_result)

    return {
        "report_path": report_path,
        "predicted_grade": ml_result["predicted_grade"],
        "confidence_score": agent_result.get("confidence_score"),
        "decided_action": agent_result.get("decided_action"),
    }


@app.get("/report/{alert_id}")
def get_report(alert_id: int):
    """Returns the most recently generated PDF report for this alert_id, if any. Report files
    are named rapport_alerte_<AlertId>_<timestamp>.pdf (see reports.pdf_report), so the most
    recent one sorts last lexicographically (timestamps are zero-padded, fixed-width)."""
    if not os.path.isdir(REPORTS_OUTPUT_DIR):
        raise HTTPException(status_code=404, detail="Aucun rapport genere pour AlertId={}".format(alert_id))

    prefix = "rapport_alerte_{}_".format(alert_id)
    candidates = sorted(f for f in os.listdir(REPORTS_OUTPUT_DIR) if f.startswith(prefix))
    if not candidates:
        raise HTTPException(status_code=404, detail="Aucun rapport genere pour AlertId={}".format(alert_id))

    latest = candidates[-1]
    return FileResponse(
        os.path.join(REPORTS_OUTPUT_DIR, latest),
        media_type="application/pdf",
        filename=latest,
    )
