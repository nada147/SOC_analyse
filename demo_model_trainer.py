"""
Test manuel de ModelTrainer, sans relancer ingestion/validation/transformation.

Réutilise le checkpoint de data_transformation le plus récent (checkpoint_dir
est fixe, jamais horodaté -- cf. SOC.entity.config_entity.TrainingPipelineConfig)
via le même mécanisme que TrainPipeline. Nécessite donc d'avoir déjà lancé au
moins une fois demo.py (ou TrainPipeline().start_data_transformation(...))
pour produire train.npy / test.npy / preprocessing.pkl.
"""

import os

from SOC.components.model_trainer import ModelTrainer
from SOC.constants import DATA_TRANSFORMATION_ARTIFACT_FILE_NAME
from SOC.entity.artifact_entity import DataTransformationArtifact
from SOC.entity.config_entity import ModelTrainerConfig, training_pipeline_config
from SOC.utils.main_utils import load_artifact

data_transformation_checkpoint = os.path.join(
    training_pipeline_config.checkpoint_dir, DATA_TRANSFORMATION_ARTIFACT_FILE_NAME
)

data_transformation_artifact = load_artifact(
    data_transformation_checkpoint, DataTransformationArtifact
)

if data_transformation_artifact is None:
    raise SystemExit(
        "Aucun checkpoint de data_transformation valide trouvé "
        f"({data_transformation_checkpoint}). Lancez d'abord data_ingestion -> "
        "data_validation -> data_transformation (ex. `python demo.py`, ou "
        "TrainPipeline().start_data_transformation(...) directement)."
    )

print(f"data_transformation_artifact réutilisé : {data_transformation_artifact}")

model_trainer = ModelTrainer(
    data_transformation_artifact=data_transformation_artifact,
    model_trainer_config=ModelTrainerConfig(),
)

model_trainer_artifact = model_trainer.initiate_model_trainer()

print(model_trainer_artifact)
