import os
from datetime import date



PROJECT_NAME: str = "SOC"

PIPELINE_NAME: str = "soc"



DATABASE_NAME: str = "soc_db"

DATABASE_USER: str = "soc_user"

DATABASE_HOST: str = "127.0.0.1"

DATABASE_PORT: int = 5433

SOC_POSTGRES_PASSWORD_KEY = "SOC_POSTGRES_PASSWORD"  



TRAIN_FILE_NAME: str = "GUIDE_train.parquet"

TEST_FILE_NAME: str = "GUIDE_test.parquet"


ARTIFACT_DIR: str = "artifact"

MODEL_FILE_NAME: str = "model.pkl"



"""
Checkpoint related constants (reprise entre étapes du pipeline)
"""
CHECKPOINT_DIR_NAME: str = "checkpoints"   # <-- PAS horodaté, contrairement à artifact_dir

DATA_INGESTION_ARTIFACT_FILE_NAME: str = "data_ingestion_artifact.json"
DATA_VALIDATION_ARTIFACT_FILE_NAME: str = "data_validation_artifact.json"


"""
Data Ingestion related constants start with DATA_INGESTION VAR NAME
"""

DATA_INGESTION_TRAIN_TABLE_NAME: str = "guide_train"
DATA_INGESTION_TEST_TABLE_NAME: str = "guide_test"

DATA_INGESTION_DIR_NAME: str = "data_ingestion"
DATA_INGESTION_FEATURE_STORE_DIR: str = "feature_store"
DATA_INGESTION_INGESTED_DIR: str = "ingested"

DATA_INGESTION_LOCAL_TRAIN_PATH: str = "C:\\Users\\THINKPAD\\SOC_analyse\\SOC\\raw_data\\GUIDE_Train.parquet"
DATA_INGESTION_LOCAL_TEST_PATH: str = "C:\\Users\\THINKPAD\\SOC_analyse\\SOC\\raw_data\\GUIDE_Test.parquet"



"""
Data Validation related constants start with DATA_VALIDATION VAR NAME
"""

DATA_VALIDATION_DIR_NAME: str = "data_validation"
DATA_VALIDATION_VALID_DIR: str = "validated"
DATA_VALIDATION_INVALID_DIR: str = "invalid"
DATA_VALIDATION_DRIFT_REPORT_DIR: str = "drift_report"
DATA_VALIDATION_DRIFT_REPORT_YAML_FILE_NAME: str = "report.yaml"
DATA_VALIDATION_DRIFT_REPORT_HTML_FILE_NAME: str = "report.html"

# Part de colonnes en drift au-delà de laquelle on bloque le pipeline
DATA_VALIDATION_DRIFT_SHARE_THRESHOLD: float = 0.5

SCHEMA_FILE_PATH: str = os.path.join("config", "schema.yaml")


"""
Data Transformation related constants start with DATA_TRANSFORMATION VAR NAME
"""

TARGET_COLUMN: str = "IncidentGrade"

# Clé de regroupement pour passer du niveau `evidence` (brut) au niveau `alerte`
ALERT_KEY_COLUMNS = ["OrgId", "IncidentId", "AlertId"]

DATA_TRANSFORMATION_DIR_NAME: str = "data_transformation"
DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR: str = "transformed"
DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR: str = "transformed_object"
DATA_TRANSFORMATION_REPORT_DIR: str = "report"

TRANSFORMED_TRAIN_FILE_NAME: str = "train.npy"
TRANSFORMED_TEST_FILE_NAME: str = "test.npy"

PREPROCESSING_OBJECT_FILE_NAME: str = "preprocessing.pkl"

DATA_TRANSFORMATION_REPORT_FILE_NAME: str = "transformation_report.yaml"

# En dessous de ce nombre d'occurrences dans le train, un DetectorId est
# regroupé dans un bucket "rare" (cf. EDA : 7813 valeurs, 52% avec < 5 occurrences)
DATA_TRANSFORMATION_MIN_DETECTOR_COUNT: int = 15

# |skewness| au-delà duquel une feature numérique de comptage est log1p-transformée
DATA_TRANSFORMATION_SKEW_THRESHOLD: float = 1.0

# Nombre de techniques MITRE ATT&CK individuelles les plus fréquentes conservées
# comme flags binaires (multi-hot). 432 techniques distinctes au total dans GUIDE
# mais très concentrées : le top 25 couvre ~85% des occurrences (mesuré sur le train).
# Les techniques hors top-K sont regroupées dans un flag unique "rare".
DATA_TRANSFORMATION_TOP_MITRE_TECHNIQUES: int = 25

# Nombre minimal d'occurrences dans le train pour qu'une technique MITRE soit
# candidate au classement par association avec la cible (V de Cramér) : en
# dessous, le score serait calculé sur un effectif trop faible pour être fiable.
DATA_TRANSFORMATION_MIN_MITRE_TECHNIQUE_COUNT: int = 50

# Diagnostic d'information mutuelle sur les features finales (post-préprocessing) :
# taille d'échantillon (même logique que l'EDA, notebook 1_EDA.ipynb, pour rester
# rapide) et seuil en dessous duquel une feature est signalée comme candidate à
# l'élagage dans une prochaine itération (mesure & rapport, pas de suppression
# automatique).
DATA_TRANSFORMATION_MI_SAMPLE_SIZE: int = 200_000
DATA_TRANSFORMATION_MI_LOW_THRESHOLD: float = 0.001

# Target encoding multiclasse (K-fold, sans fuite) : nombre de folds + lissage par colonne
DATA_TRANSFORMATION_TE_N_SPLITS: int = 5
DATA_TRANSFORMATION_TE_SMOOTHING = {
    "DetectorId_bucketed": 30.0,
    "CountryCode": 30.0,
    "main_account": 15.0,
}

DATA_TRANSFORMATION_ARTIFACT_FILE_NAME: str = "data_transformation_artifact.json"


"""
Model Trainer related constants start with MODEL_TRAINER VAR NAME
"""

MODEL_TRAINER_DIR_NAME: str = "model_trainer"
MODEL_TRAINER_TRAINED_MODEL_DIR: str = "trained_model"
MODEL_TRAINER_TRAINED_MODEL_FILE_NAME: str = "model.pkl"
MODEL_TRAINER_REPORT_DIR: str = "report"
MODEL_TRAINER_REPORT_FILE_NAME: str = "model_trainer_report.yaml"
MODEL_TRAINER_SHAP_PLOT_FILE_NAME: str = "shap_summary_true_positive.png"
MODEL_TRAINER_CONFUSION_MATRIX_FILE_NAME: str = "confusion_matrix_test.png"

MODEL_TRAINER_ARTIFACT_FILE_NAME: str = "model_trainer_artifact.json"

# Split interne train/validation pour la recherche d'hyperparamètres (stratifié).
# Le test n'est JAMAIS vu pendant la recherche, seulement pour l'évaluation finale.
MODEL_TRAINER_VALIDATION_SIZE: float = 0.15
MODEL_TRAINER_RANDOM_STATE: int = 42

# Recherche en 2 phases (cf. ModelTrainer.initiate_model_trainer) : un budget
# modeste et égal par modèle en screening, un budget large sur les finalistes
# seulement en refinement -> évite de gaspiller le budget d'essais sur des
# modèles déjà écartés.
MODEL_TRAINER_SCREENING_TRIALS_PER_MODEL: int = 3
MODEL_TRAINER_REFINEMENT_TRIALS: int = 10
MODEL_TRAINER_N_FINALISTS: int = 2

# PAS de RandomForest ici : trop gourmand en RAM sur une machine à 16 Go
# (arbres non contraints en profondeur, forêt entière chargée en mémoire).
# PAS de catboost non plus : mesuré ~4-33 min par essai sur le vrai train
# (1,38M lignes), trop lent avec le budget d'essais actuel. build_model()
# sait toujours construire les deux (cf. MODEL_TRAINER_RESERVE_MODELS), au
# cas où on voudrait les réactiver plus tard (machine plus rapide, budget
# d'essais réduit, etc.).
MODEL_TRAINER_CANDIDATE_MODELS = ["lightgbm", "xgboost"]
MODEL_TRAINER_RESERVE_MODELS = ["random_forest", "catboost"]

# Ne jamais utiliser n_jobs=-1 dans cette recherche (duplication mémoire par
# coeur, cf. contrainte 16 Go) : plafond explicite.
MODEL_TRAINER_N_JOBS: int = 4

# Pondération de la classe TruePositive dans get_class_weights : au-delà de
# 1.5, le compromis recall(TP) / recall(FP, Benign) se dégrade (mesuré empiriquement).
MODEL_TRAINER_TP_BOOST_RANGE = (1.0, 1.5)

# Planchers de protection : un modèle qui les viole est pénalisé dans le score
# composite (cf. ModelTrainer.composite_score / apply_constraint_penalty),
# même si son score brut est élevé.
MODEL_TRAINER_MIN_FP_RECALL: float = 0.55
MODEL_TRAINER_MIN_BENIGN_RECALL: float = 0.75
MODEL_TRAINER_CONSTRAINT_PENALTY: float = 0.5

MODEL_TRAINER_SCORE_WEIGHTS = {"f1_macro": 0.5, "tp_recall": 0.3, "fp_recall": 0.2}

# Ajustement post-hoc des seuils de décision (grid search sur la validation,
# cf. ModelTrainer.tune_decision_thresholds). Les seuils pondèrent la
# probabilité prédite de chaque classe avant argmax (pas un simple argmax) :
# > 1.0 favorise la classe, < 1.0 la défavorise.
MODEL_TRAINER_THRESHOLD_GRID_FP = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
MODEL_TRAINER_THRESHOLD_GRID_TP = [0.85, 0.9, 0.95, 1.0]

# Échantillon utilisé pour le summary plot SHAP (pas tout le test, pour rester léger)
MODEL_TRAINER_SHAP_SAMPLE_SIZE: int = 2000

MLFLOW_TRACKING_URI: str = "./mlruns"
MLFLOW_EXPERIMENT_NAME: str = "soc-alert-classification"


"""
Model Evaluation related constants start with MODEL_EVALUATION VAR NAME
"""

MODEL_EVALUATION_DIR_NAME: str = "model_evaluation"
MODEL_EVALUATION_REPORT_FILE_NAME: str = "model_evaluation_report.yaml"
MODEL_EVALUATION_ARTIFACT_FILE_NAME: str = "model_evaluation_artifact.json"

# Emplacement FIXE (comme CHECKPOINT_DIR_NAME), pas horodaté : c'est le
# "modèle actuellement accepté" (champion), partagé entre runs successifs.
# ModelEvaluation le LIT pour comparer ; ModelPusher (étape suivante) l'ÉCRIT
# quand un nouveau modèle est accepté.
BEST_MODEL_DIR_NAME: str = "best_model"
BEST_MODEL_FILE_NAME: str = "model.pkl"

# Marge minimale d'amélioration du score composite CONTRAINT (même critère
# que ModelTrainer.apply_constraint_penalty) pour qu'un challenger remplace le
# champion actuel. Évite d'accepter un modèle à peine différent -- bruit
# d'entraînement (resampling, seed...) -- comme une vraie amélioration.
MODEL_EVALUATION_CHANGE_THRESHOLD: float = 0.01

# Garde-fou secondaire, spécifique au métier SOC : même si le score composite
# global s'améliore, on ne remplace jamais le champion par un challenger qui
# perd plus que ça de recall TruePositive -- la mission première du modèle
# est de ne pas manquer de vraies menaces, un gain ailleurs ne compense pas.
MODEL_EVALUATION_MAX_TP_RECALL_DROP: float = 0.03


"""
Model Pusher related constants start with MODEL_PUSHER VAR NAME
"""

MODEL_PUSHER_DIR_NAME: str = "model_pusher"
MODEL_PUSHER_REPORT_FILE_NAME: str = "model_pusher_report.yaml"
MODEL_PUSHER_ARTIFACT_FILE_NAME: str = "model_pusher_artifact.json"

# Avant d'écraser best_model_file_path, l'ancien champion est déplacé ici
# (nom horodaté) plutôt que perdu -- permet un rollback manuel si le nouveau
# champion s'avère problématique malgré son acceptation par model_evaluation.
BEST_MODEL_ARCHIVE_DIR_NAME: str = "archive"

# Alias MLflow (pas un "stage", API dépréciée) pointé sur la version du
# Model Registry correspondant au champion actuel -- best-effort, visible
# dans l'UI MLflow sans avoir à lire le disque local.
MODEL_PUSHER_MLFLOW_REGISTERED_MODEL_NAME: str = "soc_alert_classifier"
MODEL_PUSHER_MLFLOW_CHAMPION_ALIAS: str = "champion"