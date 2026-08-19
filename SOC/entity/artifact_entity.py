from dataclasses import dataclass
from typing import Optional


@dataclass
class DataIngestionArtifact:
    train_file_path: str
    test_file_path: str



@dataclass
class DataValidationArtifact:
    validation_status: bool
    valid_train_file_path: str
    valid_test_file_path: str
    invalid_train_file_path: str
    invalid_test_file_path: str
    drift_report_yaml_file_path: str
    drift_report_html_file_path: str
    drifted_columns_count: int
    drifted_columns_share: float
    message: str


@dataclass
class DataTransformationArtifact:
    transformed_object_file_path: str
    transformed_train_file_path: str
    transformed_test_file_path: str
    transformation_report_file_path: str


@dataclass
class ClassificationMetricArtifact:
    f1_macro: float
    accuracy: float
    tp_recall: float
    tp_precision: float
    fp_recall: float
    fp_precision: float
    benign_recall: float
    composite_score: float


@dataclass
class ModelTrainerArtifact:
    trained_model_file_path: str
    best_model_name: str
    best_hyperparameters: dict
    decision_thresholds: dict
    train_metric_artifact: ClassificationMetricArtifact
    test_metric_artifact: ClassificationMetricArtifact
    mlflow_run_id: Optional[str] = None


@dataclass
class ModelEvaluationArtifact:
    is_model_accepted: bool
    changed_score: float
    trained_model_file_path: str
    trained_model_metric: ClassificationMetricArtifact
    evaluation_report_file_path: str
    best_model_file_path: Optional[str] = None
    best_model_metric: Optional[ClassificationMetricArtifact] = None
    rejection_reason: Optional[str] = None
    mlflow_run_id: Optional[str] = None


@dataclass
class ModelPusherArtifact:
    is_model_pushed: bool
    model_pusher_report_file_path: str
    pushed_model_file_path: Optional[str] = None
    archived_previous_model_file_path: Optional[str] = None
    source_model_file_path: Optional[str] = None
    mlflow_alias_set: bool = False