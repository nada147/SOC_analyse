import sys
import os

from SOC.exception import SocException
from SOC.logger import logging

from SOC.components.data_ingestion import DataIngestion
from SOC.components.data_validation import DataValidation
from SOC.components.data_transformation import DataTransformation
from SOC.components.model_trainer import ModelTrainer
from SOC.components.model_evaluation import ModelEvaluation
from SOC.components.model_pusher import ModelPusher

from SOC.entity.config_entity import (
    DataIngestionConfig,
    DataValidationConfig,
    DataTransformationConfig,
    ModelTrainerConfig,
    ModelEvaluationConfig,
    ModelPusherConfig,
    training_pipeline_config,
)

from SOC.entity.artifact_entity import (
    DataIngestionArtifact,
    DataValidationArtifact,
    DataTransformationArtifact,
    ModelTrainerArtifact,
    ModelEvaluationArtifact,
    ModelPusherArtifact,
)

from SOC.constants import (
    DATA_INGESTION_ARTIFACT_FILE_NAME,
    DATA_VALIDATION_ARTIFACT_FILE_NAME,
    DATA_TRANSFORMATION_ARTIFACT_FILE_NAME,
    MODEL_TRAINER_ARTIFACT_FILE_NAME,
    MODEL_EVALUATION_ARTIFACT_FILE_NAME,
    MODEL_PUSHER_ARTIFACT_FILE_NAME,
)

from SOC.utils.main_utils import save_artifact, load_artifact


class TrainPipeline:
    def __init__(self):
        self.data_ingestion_config = DataIngestionConfig()
        self.data_validation_config = DataValidationConfig()
        self.data_transformation_config = DataTransformationConfig()
        self.model_trainer_config = ModelTrainerConfig()
        self.model_evaluation_config = ModelEvaluationConfig()
        self.model_pusher_config = ModelPusherConfig()

        self.checkpoint_dir = training_pipeline_config.checkpoint_dir
        self.data_ingestion_checkpoint = os.path.join(
            self.checkpoint_dir, DATA_INGESTION_ARTIFACT_FILE_NAME
        )
        self.data_validation_checkpoint = os.path.join(
            self.checkpoint_dir, DATA_VALIDATION_ARTIFACT_FILE_NAME
        )
        self.data_transformation_checkpoint = os.path.join(
            self.checkpoint_dir, DATA_TRANSFORMATION_ARTIFACT_FILE_NAME
        )
        self.model_trainer_checkpoint = os.path.join(
            self.checkpoint_dir, MODEL_TRAINER_ARTIFACT_FILE_NAME
        )
        self.model_evaluation_checkpoint = os.path.join(
            self.checkpoint_dir, MODEL_EVALUATION_ARTIFACT_FILE_NAME
        )
        self.model_pusher_checkpoint = os.path.join(
            self.checkpoint_dir, MODEL_PUSHER_ARTIFACT_FILE_NAME
        )

    def start_data_ingestion(
        self,
        force_rerun: bool = False
    ) -> DataIngestionArtifact:
        """
        Relance l'ingestion seulement si force_rerun=True ou si
        aucun checkpoint valide n'existe.
        """
        try:
            if not force_rerun:
                cached = load_artifact(
                    self.data_ingestion_checkpoint, DataIngestionArtifact
                )
                if cached is not None:
                    logging.info(
                        "Data ingestion : checkpoint réutilisé "
                        f"({self.data_ingestion_checkpoint})"
                    )
                    return cached

            logging.info(
                "Entered the start_data_ingestion method of TrainPipeline class"
            )

            data_ingestion = DataIngestion(
                data_ingestion_config=self.data_ingestion_config
            )
            data_ingestion_artifact = data_ingestion.initiate_data_ingestion()

            save_artifact(data_ingestion_artifact, self.data_ingestion_checkpoint)

            logging.info(
                "Exited the start_data_ingestion method of TrainPipeline class"
            )

            return data_ingestion_artifact

        except Exception as e:
            raise SocException(e, sys) from e

    def start_data_validation(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        force_rerun: bool = False
    ) -> DataValidationArtifact:
        """
        Relance la validation seulement si force_rerun=True ou si
        aucun checkpoint valide n'existe.
        """
        try:
            if not force_rerun:
                cached = load_artifact(
                    self.data_validation_checkpoint, DataValidationArtifact
                )
                if cached is not None:
                    logging.info(
                        "Data validation : checkpoint réutilisé "
                        f"({self.data_validation_checkpoint})"
                    )
                    return cached

            logging.info(
                "Entered the start_data_validation method of TrainPipeline class"
            )

            data_validation = DataValidation(
                data_ingestion_artifact=data_ingestion_artifact,
                data_validation_config=self.data_validation_config,
            )
            data_validation_artifact = data_validation.initiate_data_validation()

            save_artifact(data_validation_artifact, self.data_validation_checkpoint)

            logging.info(
                "Exited the start_data_validation method of TrainPipeline class"
            )

            return data_validation_artifact

        except Exception as e:
            raise SocException(e, sys) from e

    def start_data_transformation(
        self,
        data_validation_artifact: DataValidationArtifact,
        force_rerun: bool = False
    ) -> DataTransformationArtifact:
        """
        Relance la transformation seulement si force_rerun=True ou si
        aucun checkpoint valide n'existe.
        """
        try:
            if not force_rerun:
                cached = load_artifact(
                    self.data_transformation_checkpoint, DataTransformationArtifact
                )
                if cached is not None:
                    logging.info(
                        "Data transformation : checkpoint réutilisé "
                        f"({self.data_transformation_checkpoint})"
                    )
                    return cached

            logging.info(
                "Entered the start_data_transformation method of TrainPipeline class"
            )

            data_transformation = DataTransformation(
                data_validation_artifact=data_validation_artifact,
                data_transformation_config=self.data_transformation_config,
            )
            data_transformation_artifact = data_transformation.initiate_data_transformation()

            save_artifact(data_transformation_artifact, self.data_transformation_checkpoint)

            logging.info(
                "Exited the start_data_transformation method of TrainPipeline class"
            )

            return data_transformation_artifact

        except Exception as e:
            raise SocException(e, sys) from e

    def start_model_trainer(
        self,
        data_transformation_artifact: DataTransformationArtifact,
        force_rerun: bool = False
    ) -> ModelTrainerArtifact:
        """
        Relance l'entraînement seulement si force_rerun=True ou si aucun
        checkpoint valide n'existe. Étape volontairement coûteuse (recherche
        d'hyperparamètres en 2 phases) -> le checkpoint évite de la relancer
        par accident.
        """
        try:
            if not force_rerun:
                cached = load_artifact(self.model_trainer_checkpoint, ModelTrainerArtifact)
                if cached is not None:
                    logging.info(
                        "Model trainer : checkpoint réutilisé "
                        f"({self.model_trainer_checkpoint})"
                    )
                    return cached

            logging.info(
                "Entered the start_model_trainer method of TrainPipeline class"
            )

            model_trainer = ModelTrainer(
                data_transformation_artifact=data_transformation_artifact,
                model_trainer_config=self.model_trainer_config,
            )
            model_trainer_artifact = model_trainer.initiate_model_trainer()

            save_artifact(model_trainer_artifact, self.model_trainer_checkpoint)

            logging.info(
                "Exited the start_model_trainer method of TrainPipeline class"
            )

            return model_trainer_artifact

        except Exception as e:
            raise SocException(e, sys) from e

    def start_model_evaluation(
        self,
        data_validation_artifact: DataValidationArtifact,
        model_trainer_artifact: ModelTrainerArtifact,
        force_rerun: bool = False
    ) -> ModelEvaluationArtifact:
        """
        Relance l'évaluation seulement si force_rerun=True ou si aucun
        checkpoint valide n'existe. Ne dépend PAS du checkpoint model_trainer :
        un nouveau model_trainer_artifact (juste produit ou rechargé) doit
        toujours être réévalué contre le champion actuel.
        """
        try:
            if not force_rerun:
                cached = load_artifact(self.model_evaluation_checkpoint, ModelEvaluationArtifact)
                if cached is not None and cached.trained_model_file_path == model_trainer_artifact.trained_model_file_path:
                    logging.info(
                        "Model evaluation : checkpoint réutilisé "
                        f"({self.model_evaluation_checkpoint})"
                    )
                    return cached

            logging.info(
                "Entered the start_model_evaluation method of TrainPipeline class"
            )

            model_evaluation = ModelEvaluation(
                data_validation_artifact=data_validation_artifact,
                model_trainer_artifact=model_trainer_artifact,
                model_evaluation_config=self.model_evaluation_config,
                model_trainer_config=self.model_trainer_config,
            )
            model_evaluation_artifact = model_evaluation.initiate_model_evaluation()

            save_artifact(model_evaluation_artifact, self.model_evaluation_checkpoint)

            logging.info(
                "Exited the start_model_evaluation method of TrainPipeline class"
            )

            return model_evaluation_artifact

        except Exception as e:
            raise SocException(e, sys) from e

    def start_model_pusher(
        self,
        model_trainer_artifact: ModelTrainerArtifact,
        model_evaluation_artifact: ModelEvaluationArtifact,
        force_rerun: bool = False
    ) -> ModelPusherArtifact:
        """
        Relance la publication seulement si force_rerun=True ou si aucun
        checkpoint valide n'existe. Comme model_evaluation, ne dépend pas
        d'un checkpoint model_trainer figé : réévalué à chaque nouveau
        model_trainer_artifact pour ne jamais republier/archiver deux fois
        le même modèle.
        """
        try:
            if not force_rerun:
                cached = load_artifact(self.model_pusher_checkpoint, ModelPusherArtifact)
                if cached is not None and cached.source_model_file_path == model_trainer_artifact.trained_model_file_path:
                    logging.info(
                        "Model pusher : checkpoint réutilisé "
                        f"({self.model_pusher_checkpoint})"
                    )
                    return cached

            logging.info(
                "Entered the start_model_pusher method of TrainPipeline class"
            )

            model_pusher = ModelPusher(
                model_trainer_artifact=model_trainer_artifact,
                model_evaluation_artifact=model_evaluation_artifact,
                model_pusher_config=self.model_pusher_config,
                model_trainer_config=self.model_trainer_config,
            )
            model_pusher_artifact = model_pusher.initiate_model_pusher()

            save_artifact(model_pusher_artifact, self.model_pusher_checkpoint)

            logging.info(
                "Exited the start_model_pusher method of TrainPipeline class"
            )

            return model_pusher_artifact

        except Exception as e:
            raise SocException(e, sys) from e

    def run_pipeline(
        self,
        force_data_ingestion: bool = False,
        force_data_validation: bool = False,
        force_data_transformation: bool = False,
        force_model_trainer: bool = False,
        force_model_evaluation: bool = False,
        force_model_pusher: bool = False,
    ) -> None:
        try:
            data_ingestion_artifact = self.start_data_ingestion(
                force_rerun=force_data_ingestion
            )

            data_validation_artifact = self.start_data_validation(
                data_ingestion_artifact=data_ingestion_artifact,
                force_rerun=force_data_validation,
            )

            if not data_validation_artifact.validation_status:
                raise Exception(
                    f"Data validation failed : {data_validation_artifact.message}"
                )

            logging.info(
                f"Pipeline data validation OK "
                f"({data_validation_artifact.drifted_columns_share:.1%} de dérive)"
            )

            data_transformation_artifact = self.start_data_transformation(
                data_validation_artifact=data_validation_artifact,
                force_rerun=force_data_transformation,
            )

            logging.info(
                f"Pipeline data transformation OK : "
                f"{data_transformation_artifact.transformed_train_file_path}, "
                f"{data_transformation_artifact.transformed_test_file_path}"
            )

            model_trainer_artifact = self.start_model_trainer(
                data_transformation_artifact=data_transformation_artifact,
                force_rerun=force_model_trainer,
            )

            logging.info(
                f"Pipeline model trainer OK : {model_trainer_artifact.best_model_name} "
                f"(test f1_macro={model_trainer_artifact.test_metric_artifact.f1_macro:.4f}, "
                f"test tp_recall={model_trainer_artifact.test_metric_artifact.tp_recall:.4f}, "
                f"test fp_recall={model_trainer_artifact.test_metric_artifact.fp_recall:.4f})"
            )

            model_evaluation_artifact = self.start_model_evaluation(
                data_validation_artifact=data_validation_artifact,
                model_trainer_artifact=model_trainer_artifact,
                force_rerun=force_model_evaluation,
            )

            logging.info(
                f"Pipeline model evaluation OK : "
                f"{'ACCEPTÉ' if model_evaluation_artifact.is_model_accepted else 'REFUSÉ'} "
                f"(changed_score={model_evaluation_artifact.changed_score:.4f})"
                + (
                    f" -- {model_evaluation_artifact.rejection_reason}"
                    if model_evaluation_artifact.rejection_reason else ""
                )
            )

            model_pusher_artifact = self.start_model_pusher(
                model_trainer_artifact=model_trainer_artifact,
                model_evaluation_artifact=model_evaluation_artifact,
                force_rerun=force_model_pusher,
            )

            logging.info(
                f"Pipeline model pusher OK : "
                + (
                    f"nouveau champion publié ({model_pusher_artifact.pushed_model_file_path})"
                    if model_pusher_artifact.is_model_pushed
                    else "rien publié (challenger non accepté)"
                )
            )

        except Exception as e:
            raise SocException(e, sys)