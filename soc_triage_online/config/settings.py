"""Configuration settings for soc_triage_online: file paths shared across the package."""

import os

# soc_triage_online/ package directory (this file lives in soc_triage_online/config/).
PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Repository root (parent of soc_triage_online/).
REPO_ROOT = os.path.dirname(PACKAGE_DIR)

# Raw GUIDE_Train.parquet evidence-level dataset (Phase 1 source data), confirmed with the user.
RAW_GUIDE_TRAIN_PATH = os.path.join(REPO_ROOT, "notebook", "GUIDE_Train.parquet")

# Raw GUIDE_Test.parquet evidence-level dataset, confirmed with the user (same notebook/ dir as train).
RAW_GUIDE_TEST_PATH = os.path.join(REPO_ROOT, "notebook", "GUIDE_Test.parquet")

# Directory holding the unified entity history table.
ENTITY_HISTORY_DIR = os.path.join(PACKAGE_DIR, "data", "entity_history")

# Path to the single unified entity history parquet file (account/device/ip/hash verdict summaries).
ENTITY_HISTORY_FILE = os.path.join(ENTITY_HISTORY_DIR, "entity_history.parquet")

# Directory holding MITRE ATT&CK knowledge base artifacts (raw STIX bundle + extracted table).
MITRE_KB_DIR = os.path.join(PACKAGE_DIR, "data", "knowledge_base")

# Public MITRE ATT&CK enterprise STIX 2.1 bundle (no auth required).
MITRE_ATTACK_URL = "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/enterprise-attack/enterprise-attack.json"

# Raw STIX bundle, downloaded once (see rag.indexers.mitre_attack.download_mitre_attack).
MITRE_ATTACK_RAW_JSON = os.path.join(MITRE_KB_DIR, "mitre_attack_raw.json")

# Extracted, flattened technique lookup table (technique_id -> name/description/tactics/...).
MITRE_TECHNIQUES_FILE = os.path.join(MITRE_KB_DIR, "mitre_techniques.parquet")

# Directory holding exported full-evidence alert datasets (see data_prep.build_alerts_dataset).
ALERTS_DIR = os.path.join(PACKAGE_DIR, "data", "alerts")

# Default output path for the sampled, full-evidence alerts dataset.
ALERTS_DATASET_FILE = os.path.join(ALERTS_DIR, "alerts_with_evidence.json")

# Raw CISA COUN7ER countermeasures dataset, copied from cisagov/playbook-ng
# (shared/data/datasets/coun7er/latest.json) -- see rag.indexers.coun7er for the extraction.
COUN7ER_RAW_JSON = os.path.join(MITRE_KB_DIR, "coun7er_raw.json")

# Extracted (technique_id, countermeasure) pair table -- one row per technique a countermeasure covers.
COUN7ER_COUNTERMEASURES_FILE = os.path.join(MITRE_KB_DIR, "coun7er_countermeasures.parquet")

# Phase 1 (SOC/) production model artifact: a pickled SOC.entity.estimator.SOCModel (preprocessing
# object + trained model + decision thresholds), published by SOC.components.model_pusher. This
# is the Phase1->Phase2 bridge's only dependency on SOC/ -- see ml_client.ml_predictor.
SOC_MODEL_FILE = os.path.join(REPO_ROOT, "artifact", "best_model", "model.pkl")

# Directory where generated PDF reports (see reports.pdf_report) are written.
REPORTS_OUTPUT_DIR = os.path.join(PACKAGE_DIR, "reports", "output")
