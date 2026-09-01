"""
Phase1->Phase2 bridge: runs an alert's raw evidence rows through the production Phase 1 model
(SOC.entity.estimator.SOCModel, published by SOC.components.model_pusher to SOC_MODEL_FILE).

Deliberately thin: this module does NOT reimplement any preprocessing/aggregation logic. It only
adapts data.alerts.alerts_with_evidence.json's per-row evidence dicts (all fields stringified,
see data_prep.build_alerts_dataset._row_to_evidence_dict) into the raw, on-disk-parquet shape
that SOC.components.data_transformation.DataTransformation.build_alert_level expects, then hands
the resulting alert-level DataFrame to SOCModel.predict()/predict_proba() exactly as SOC/ itself
does at evaluation time (see SOC.components.model_evaluation.ModelEvaluation.evaluate_model).

IMPORTANT: importing SOC.* requires the repository root on sys.path. Every call site in this
project invokes Python from the repo root (`python -m soc_triage_online....`), which puts the
repo root at sys.path[0] automatically -- no manual path manipulation needed there. If this
module is ever imported from a process started elsewhere, the caller is responsible for putting
the repo root on sys.path first.
"""

import logging
import os
import tempfile

import pandas as pd

from soc_triage_online.config.settings import SOC_MODEL_FILE

logger = logging.getLogger(__name__)

# Columns in an evidence row that hold GUIDE's anonymized numeric ids/counters -- must be
# coerced back from the JSON-string form (see _row_to_evidence_dict) to real numbers before
# DataTransformation.build_alert_level touches them. Getting this wrong doesn't raise -- it
# silently breaks DetectorId bucketing / target-encoding lookups (a string "524" never matches
# an int64 key in the maps learned at training), so this list is deliberately explicit rather
# than "everything that isn't obviously text".
_NUMERIC_EVIDENCE_COLUMNS = [
    "OrgId", "IncidentId", "AlertId", "DetectorId", "CountryCode",
    "AccountUpn", "DeviceId", "IpAddress", "Sha256", "Url",
    "AccountSid", "AccountObjectId", "AccountName", "DeviceName",
    "NetworkMessageId", "EmailClusterId", "RegistryKey", "FileName", "FolderPath",
]

# Columns DataTransformation.build_alert_level reads (see its several narrow pd.read_parquet
# passes) that data_prep.build_alerts_dataset.EVIDENCE_COLUMNS does NOT export into
# alerts_with_evidence.json -- confirmed by comparing both lists, not assumed. Added as
# all-null columns so build_alert_level's column-scoped reads don't KeyError; their absence
# just means those specific features fall back to their "missing" handling (same as any other
# GUIDE alert with unset AlertTitle/Action*/ThreatFamily/etc., which is the common case anyway).
_COLUMNS_MISSING_FROM_EVIDENCE_EXPORT = [
    "AlertTitle", "ActionGrouped", "ActionGranular",
    "ThreatFamily", "ResourceType", "Roles", "AntispamDirection",
]

# Loaded once, cached for the process lifetime -- predict_alert() may be called many times per
# run_full_pipeline.py / API session, and reloading+unpickling a multi-MB model every call would
# be wasteful.
_cached_model = None


def _load_model():
    """Load and cache SOC_MODEL_FILE. Raises a clear, actionable error if it's missing --
    never lets a raw FileNotFoundError/pickle error surface to the caller."""
    global _cached_model
    if _cached_model is not None:
        return _cached_model

    if not os.path.exists(SOC_MODEL_FILE):
        raise RuntimeError(
            "Phase 1 model introuvable a {!r}. Il doit etre publie par "
            "SOC.components.model_pusher (voir SOC/entity/config_entity.py::ModelPusherConfig) "
            "avant que ml_client puisse predire quoi que ce soit -- lance le pipeline "
            "d'entrainement Phase 1 (demo.py) au moins une fois.".format(SOC_MODEL_FILE)
        )

    logger.info("Loading Phase 1 model from %s", SOC_MODEL_FILE)
    # Imported lazily: SOC.utils.main_utils pulls in dill/from_root/PyYAML, dependencies this
    # module needs but the rest of soc_triage_online does not -- no need to pay that import cost
    # for callers that never touch ml_client.
    from SOC.utils.main_utils import load_object
    _cached_model = load_object(SOC_MODEL_FILE)
    return _cached_model


def _evidence_rows_to_raw_alert_df(evidence_rows):
    """
    Turn one alert's evidence rows (list of dicts, same shape as alerts_with_evidence.json's
    "evidence" list -- every field a string or None) into the single-row, alert-level DataFrame
    DataTransformation.build_alert_level would produce from the equivalent slice of a real GUIDE
    parquet file.

    Does not reimplement build_alert_level's aggregation: writes a temporary parquet file (the
    same on-disk shape build_alert_level reads) and calls it directly.
    """
    from SOC.components.data_transformation import DataTransformation

    if not evidence_rows:
        raise ValueError("predict_alert() requires at least one evidence row, got an empty list")

    df = pd.DataFrame(evidence_rows)

    for col in _NUMERIC_EVIDENCE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in _COLUMNS_MISSING_FROM_EVIDENCE_EXPORT:
        if col not in df.columns:
            df[col] = None

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = os.path.join(tmp_dir, "one_alert_evidence.parquet")
        df.to_parquet(tmp_path, index=False)
        alert_level_df = DataTransformation.build_alert_level(tmp_path)

    if len(alert_level_df) != 1:
        raise ValueError(
            "expected evidence_rows to describe exactly one alert (one distinct "
            "OrgId/IncidentId/AlertId), got {} after aggregation".format(len(alert_level_df))
        )

    return alert_level_df


def predict_alert(alert_evidence_rows):
    """
    Run one alert's raw evidence rows through the Phase 1 model.

    :param alert_evidence_rows: list of evidence dicts for ONE alert, same format as an entry's
        "evidence" list in data/alerts/alerts_with_evidence.json (see
        data_prep.build_alerts_dataset._row_to_evidence_dict) -- every field a string or None.
    :return: {
        "predicted_grade": "BenignPositive" | "FalsePositive" | "TruePositive",
        "probabilities": {"BenignPositive": float, "FalsePositive": float, "TruePositive": float},
    }
    """
    from SOC.entity.estimator import TargetValueMapping

    alert_df = _evidence_rows_to_raw_alert_df(alert_evidence_rows)
    model = _load_model()

    # model.predict() applies decision_thresholds internally (see SOC/entity/estimator.py::
    # SOCModel.predict / apply_decision_thresholds) -- NOT a raw argmax on predict_proba, so
    # predicted_grade below is already threshold-adjusted, exactly like SOC/'s own evaluation.
    encoded_prediction = model.predict(alert_df)[0]
    probabilities = model.trained_model_object.predict_proba(model._apply_preprocessing(alert_df))[0]

    reverse_mapping = TargetValueMapping().reverse_mapping()  # {0: "BenignPositive", ...}
    grade_order = [reverse_mapping[i] for i in range(len(probabilities))]

    return {
        "predicted_grade": reverse_mapping[int(encoded_prediction)],
        "probabilities": {grade: float(p) for grade, p in zip(grade_order, probabilities)},
    }
