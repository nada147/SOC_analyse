import os

from SOC.constants import *
from dataclasses import dataclass, field
from datetime import datetime


TIMESTAMP: str = datetime.now().strftime("%m_%d_%Y_%H_%M_%S")


@dataclass
class TrainingPipelineConfig:
    pipeline_name: str = PIPELINE_NAME
    artifact_dir: str = os.path.join(ARTIFACT_DIR, TIMESTAMP)
    checkpoint_dir: str = os.path.join(ARTIFACT_DIR, CHECKPOINT_DIR_NAME)  # <-- fixe, jamais horodaté
    timestamp: str = TIMESTAMP


training_pipeline_config: TrainingPipelineConfig = TrainingPipelineConfig()

@dataclass
class DataIngestionConfig:

    data_ingestion_dir: str = os.path.join(
        training_pipeline_config.artifact_dir, DATA_INGESTION_DIR_NAME
    )

    train_feature_store_file_path: str = os.path.join(
        data_ingestion_dir, DATA_INGESTION_FEATURE_STORE_DIR, TRAIN_FILE_NAME
    )
    test_feature_store_file_path: str = os.path.join(
        data_ingestion_dir, DATA_INGESTION_FEATURE_STORE_DIR, TEST_FILE_NAME
    )

    training_file_path: str = os.path.join(
        data_ingestion_dir, DATA_INGESTION_INGESTED_DIR, TRAIN_FILE_NAME
    )
    testing_file_path: str = os.path.join(
        data_ingestion_dir, DATA_INGESTION_INGESTED_DIR, TEST_FILE_NAME
    )

    train_table_name: str = DATA_INGESTION_TRAIN_TABLE_NAME
    test_table_name: str = DATA_INGESTION_TEST_TABLE_NAME

    local_train_path: str = DATA_INGESTION_LOCAL_TRAIN_PATH
    local_test_path: str = DATA_INGESTION_LOCAL_TEST_PATH


@dataclass
class DataValidationConfig:

    data_validation_dir: str = os.path.join(
        training_pipeline_config.artifact_dir, DATA_VALIDATION_DIR_NAME
    )

    valid_train_file_path: str = os.path.join(
        data_validation_dir, DATA_VALIDATION_VALID_DIR, TRAIN_FILE_NAME
    )
    valid_test_file_path: str = os.path.join(
        data_validation_dir, DATA_VALIDATION_VALID_DIR, TEST_FILE_NAME
    )

    invalid_train_file_path: str = os.path.join(
        data_validation_dir, DATA_VALIDATION_INVALID_DIR, TRAIN_FILE_NAME
    )
    invalid_test_file_path: str = os.path.join(
        data_validation_dir, DATA_VALIDATION_INVALID_DIR, TEST_FILE_NAME
    )

    drift_report_yaml_file_path: str = os.path.join(
        data_validation_dir, DATA_VALIDATION_DRIFT_REPORT_DIR,
        DATA_VALIDATION_DRIFT_REPORT_YAML_FILE_NAME
    )
    drift_report_html_file_path: str = os.path.join(
        data_validation_dir, DATA_VALIDATION_DRIFT_REPORT_DIR,
        DATA_VALIDATION_DRIFT_REPORT_HTML_FILE_NAME
    )


@dataclass
class DataTransformationConfig:

    data_transformation_dir: str = os.path.join(
        training_pipeline_config.artifact_dir, DATA_TRANSFORMATION_DIR_NAME
    )

    transformed_train_file_path: str = os.path.join(
        data_transformation_dir, DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR,
        TRANSFORMED_TRAIN_FILE_NAME
    )
    transformed_test_file_path: str = os.path.join(
        data_transformation_dir, DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR,
        TRANSFORMED_TEST_FILE_NAME
    )

    transformed_object_file_path: str = os.path.join(
        data_transformation_dir, DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR,
        PREPROCESSING_OBJECT_FILE_NAME
    )

    transformation_report_file_path: str = os.path.join(
        data_transformation_dir, DATA_TRANSFORMATION_REPORT_DIR,
        DATA_TRANSFORMATION_REPORT_FILE_NAME
    )


@dataclass
class ModelTrainerConfig:

    model_trainer_dir: str = os.path.join(
        training_pipeline_config.artifact_dir, MODEL_TRAINER_DIR_NAME
    )

    trained_model_file_path: str = os.path.join(
        model_trainer_dir, MODEL_TRAINER_TRAINED_MODEL_DIR,
        MODEL_TRAINER_TRAINED_MODEL_FILE_NAME
    )

    model_trainer_report_file_path: str = os.path.join(
        model_trainer_dir, MODEL_TRAINER_REPORT_DIR,
        MODEL_TRAINER_REPORT_FILE_NAME
    )

    shap_plot_file_path: str = os.path.join(
        model_trainer_dir, MODEL_TRAINER_REPORT_DIR,
        MODEL_TRAINER_SHAP_PLOT_FILE_NAME
    )

    confusion_matrix_file_path: str = os.path.join(
        model_trainer_dir, MODEL_TRAINER_REPORT_DIR,
        MODEL_TRAINER_CONFUSION_MATRIX_FILE_NAME
    )

    validation_size: float = MODEL_TRAINER_VALIDATION_SIZE
    random_state: int = MODEL_TRAINER_RANDOM_STATE

    # field(default_factory=...) plutôt que __post_init__ : c'est l'idiome
    # standard des dataclasses pour un défaut mutable (list/dict), pas besoin
    # de reconstruire une copie de chaque champ dans une méthode séparée.
    candidate_models: list = field(default_factory=lambda: list(MODEL_TRAINER_CANDIDATE_MODELS))

    screening_trials_per_model: int = MODEL_TRAINER_SCREENING_TRIALS_PER_MODEL
    refinement_trials: int = MODEL_TRAINER_REFINEMENT_TRIALS
    n_finalists: int = MODEL_TRAINER_N_FINALISTS

    tp_boost_range: tuple = MODEL_TRAINER_TP_BOOST_RANGE
    min_fp_recall: float = MODEL_TRAINER_MIN_FP_RECALL
    min_benign_recall: float = MODEL_TRAINER_MIN_BENIGN_RECALL
    constraint_penalty: float = MODEL_TRAINER_CONSTRAINT_PENALTY

    threshold_grid_fp: list = field(default_factory=lambda: list(MODEL_TRAINER_THRESHOLD_GRID_FP))
    threshold_grid_tp: list = field(default_factory=lambda: list(MODEL_TRAINER_THRESHOLD_GRID_TP))

    shap_sample_size: int = MODEL_TRAINER_SHAP_SAMPLE_SIZE
    n_jobs: int = MODEL_TRAINER_N_JOBS

    mlflow_tracking_uri: str = MLFLOW_TRACKING_URI
    mlflow_experiment_name: str = MLFLOW_EXPERIMENT_NAME


@dataclass
class ModelEvaluationConfig:

    model_evaluation_dir: str = os.path.join(
        training_pipeline_config.artifact_dir, MODEL_EVALUATION_DIR_NAME
    )

    evaluation_report_file_path: str = os.path.join(
        model_evaluation_dir, MODEL_EVALUATION_REPORT_FILE_NAME
    )

    # Fixe (comme checkpoint_dir), PAS horodaté : cf. constants.BEST_MODEL_DIR_NAME.
    best_model_file_path: str = os.path.join(
        ARTIFACT_DIR, BEST_MODEL_DIR_NAME, BEST_MODEL_FILE_NAME
    )

    change_threshold: float = MODEL_EVALUATION_CHANGE_THRESHOLD
    max_tp_recall_drop: float = MODEL_EVALUATION_MAX_TP_RECALL_DROP


@dataclass
class ModelPusherConfig:

    model_pusher_dir: str = os.path.join(
        training_pipeline_config.artifact_dir, MODEL_PUSHER_DIR_NAME
    )

    model_pusher_report_file_path: str = os.path.join(
        model_pusher_dir, MODEL_PUSHER_REPORT_FILE_NAME
    )

    # Fixe (comme checkpoint_dir), PAS horodaté : le même emplacement que
    # ModelEvaluationConfig.best_model_file_path -- c'est ce fichier que
    # ModelPusher écrit et que ModelEvaluation lit au run suivant.
    best_model_file_path: str = os.path.join(
        ARTIFACT_DIR, BEST_MODEL_DIR_NAME, BEST_MODEL_FILE_NAME
    )
    archive_dir: str = os.path.join(
        ARTIFACT_DIR, BEST_MODEL_DIR_NAME, BEST_MODEL_ARCHIVE_DIR_NAME
    )

    mlflow_registered_model_name: str = MODEL_PUSHER_MLFLOW_REGISTERED_MODEL_NAME
    mlflow_champion_alias: str = MODEL_PUSHER_MLFLOW_CHAMPION_ALIAS