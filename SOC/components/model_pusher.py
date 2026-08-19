import os
import shutil
import sys

# Même fix que model_trainer.py (MLflow >= 3.x refuse le backend fichier plat
# sans opt-in explicite) : nécessaire ici aussi car model_pusher peut être
# importé/utilisé indépendamment de model_trainer (ex. un script de rollback).
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import mlflow

from SOC.entity.config_entity import ModelPusherConfig, ModelTrainerConfig, training_pipeline_config
from SOC.entity.artifact_entity import (
    ModelEvaluationArtifact,
    ModelPusherArtifact,
    ModelTrainerArtifact,
)
from SOC.exception import SocException
from SOC.logger import logging
from SOC.utils.main_utils import write_yaml_file


class ModelPusher:
    """
    Dernière étape du pipeline d'entraînement : si `model_evaluation` a
    accepté le challenger, le publie comme nouveau modèle CHAMPION à
    l'emplacement fixe `best_model_file_path` -- c'est ce fichier que
    `model_evaluation` comparera au prochain challenger, et celui qu'une
    future API de service chargerait pour prédire en production.

    PAS un déploiement cloud : cette étape rend l'artefact disponible à un
    endroit connu (ici, local), elle ne fait tourner aucun service de
    prédiction (cf. discussion projet -- publier != déployer).

    Choix par défaut (aucune contrainte projet explicite ne s'y opposait) :
      - Push LOCAL uniquement (copie de fichier), pas de cloud (S3/Azure) --
        rien dans le projet n'en a besoin aujourd'hui (`app.py` est vide).
      - Automatique : appelé dans `run_pipeline()` juste après
        `model_evaluation`, cohérent avec le reste du pipeline (aucune autre
        étape n'attend de validation humaine intermédiaire).
      - L'ancien champion est ARCHIVÉ (jamais juste écrasé) avant d'être
        remplacé -- permet un rollback manuel, et échos volontaire à un
        incident récent où un modèle entraîné avait été supprimé par erreur
        sans copie de secours.
      - Écriture ATOMIQUE (fichier temporaire + `os.replace`) : un crash en
        plein milieu de la publication ne laisse jamais `best_model_file_path`
        dans un état à moitié écrit.
      - Promotion d'alias MLflow ("champion") en best-effort : utile pour
        visualiser dans l'UI MLflow quelle version est en production, mais
        un échec ici (registre inaccessible, version introuvable...) ne doit
        JAMAIS faire échouer la publication locale, qui est la seule chose
        dont le reste du pipeline dépend réellement.
    """

    def __init__(
        self,
        model_trainer_artifact: ModelTrainerArtifact,
        model_evaluation_artifact: ModelEvaluationArtifact,
        model_pusher_config: ModelPusherConfig,
        model_trainer_config: ModelTrainerConfig = None,
    ):
        """
        :param model_trainer_artifact:
            output reference of model trainer artifact stage (le challenger
            à publier, si accepté)
        :param model_evaluation_artifact:
            output reference of model evaluation artifact stage (porte la
            décision is_model_accepted)
        :param model_pusher_config:
            configuration for model pusher
        :param model_trainer_config:
            configuration réutilisée uniquement pour son mlflow_tracking_uri
            (même expérience que ModelTrainer/ModelEvaluation). Par défaut,
            une config neuve (mêmes constantes projet).
        """
        try:
            self.model_trainer_artifact = model_trainer_artifact
            self.model_evaluation_artifact = model_evaluation_artifact
            self.model_pusher_config = model_pusher_config
            self.model_trainer_config = model_trainer_config or ModelTrainerConfig()

        except Exception as e:
            raise SocException(e, sys) from e

    def archive_previous_champion(self) -> str:
        """
        Method Name :
            archive_previous_champion

        Description :
            Déplace l'actuel `best_model_file_path` (s'il existe) vers
            `archive_dir` avec un nom horodaté, AVANT tout remplacement.

        Output :
            Chemin d'archive, ou None si aucun champion précédent n'existait
            (premier modèle du projet -- cas bootstrap de model_evaluation).
        """
        try:
            cfg = self.model_pusher_config
            if not os.path.exists(cfg.best_model_file_path):
                return None

            os.makedirs(cfg.archive_dir, exist_ok=True)
            archive_path = os.path.join(
                cfg.archive_dir, f"model_{training_pipeline_config.timestamp}.pkl"
            )
            shutil.move(cfg.best_model_file_path, archive_path)

            logging.info(f"Ancien champion archivé : {archive_path}")

            return archive_path

        except Exception as e:
            raise SocException(e, sys) from e

    def promote_mlflow_alias(self) -> bool:
        """
        Method Name :
            promote_mlflow_alias

        Description :
            Pointe l'alias MLflow (`mlflow_champion_alias`) sur la version du
            Model Registry correspondant à `model_trainer_artifact.mlflow_run_id`.
            Best-effort : ne lève jamais, retourne juste False en cas d'échec
            (cf. docstring de la classe -- non bloquant pour la publication).

        Output :
            bool : True si l'alias a été mis à jour avec succès.
        """
        try:
            cfg = self.model_pusher_config
            run_id = self.model_trainer_artifact.mlflow_run_id
            if not run_id:
                return False

            mlflow.set_tracking_uri(self.model_trainer_config.mlflow_tracking_uri)
            client = mlflow.MlflowClient()

            versions = client.search_model_versions(f"run_id='{run_id}'")
            matching = [v for v in versions if v.name == cfg.mlflow_registered_model_name]
            if not matching:
                logging.warning(
                    f"Aucune version de '{cfg.mlflow_registered_model_name}' trouvée pour "
                    f"le run {run_id} -- alias MLflow non mis à jour."
                )
                return False

            version = matching[0].version
            client.set_registered_model_alias(
                cfg.mlflow_registered_model_name, cfg.mlflow_champion_alias, version
            )
            logging.info(
                f"Alias MLflow '{cfg.mlflow_champion_alias}' pointé sur "
                f"{cfg.mlflow_registered_model_name} v{version}"
            )

            return True

        except Exception as e:
            logging.warning(f"Échec de la promotion d'alias MLflow (non bloquant) : {e}")
            return False

    def initiate_model_pusher(self) -> ModelPusherArtifact:
        """
        Method Name :
            initiate_model_pusher

        Description :
            Publie le challenger comme nouveau champion SI ET SEULEMENT SI
            `model_evaluation` l'a accepté. Sinon, ne fait rien -- le
            champion actuel reste en place, ce n'est pas une erreur, juste
            l'absence de changement.

        Output :
            ModelPusherArtifact

        On Failure :
            Write an exception log and raise an exception.
        """
        logging.info("Entered initiate_model_pusher method of ModelPusher class")

        try:
            cfg = self.model_pusher_config

            if not self.model_evaluation_artifact.is_model_accepted:
                logging.info(
                    "Challenger non accepté par model_evaluation -- rien à publier, "
                    "le champion actuel reste en place."
                )
                report = {
                    "is_model_pushed": False,
                    "reason": "Challenger non accepté par model_evaluation",
                    "source_model_file_path": self.model_trainer_artifact.trained_model_file_path,
                }
                write_yaml_file(cfg.model_pusher_report_file_path, report)

                model_pusher_artifact = ModelPusherArtifact(
                    is_model_pushed=False,
                    model_pusher_report_file_path=cfg.model_pusher_report_file_path,
                    source_model_file_path=self.model_trainer_artifact.trained_model_file_path,
                )

                logging.info(f"Model pusher artifact: {model_pusher_artifact}")
                logging.info("Exited initiate_model_pusher method of ModelPusher class")

                return model_pusher_artifact

            # --- Challenger accepté : publication ---
            archived_path = self.archive_previous_champion()

            os.makedirs(os.path.dirname(cfg.best_model_file_path), exist_ok=True)
            tmp_path = cfg.best_model_file_path + ".tmp"
            shutil.copy2(self.model_trainer_artifact.trained_model_file_path, tmp_path)
            os.replace(tmp_path, cfg.best_model_file_path)  # atomique (même volume)

            logging.info(f"Nouveau champion publié : {cfg.best_model_file_path}")

            mlflow_alias_set = self.promote_mlflow_alias()

            report = {
                "is_model_pushed": True,
                "pushed_model_file_path": cfg.best_model_file_path,
                "archived_previous_model_file_path": archived_path,
                "source_model_file_path": self.model_trainer_artifact.trained_model_file_path,
                "source_mlflow_run_id": self.model_trainer_artifact.mlflow_run_id,
                "mlflow_alias_set": mlflow_alias_set,
            }
            write_yaml_file(cfg.model_pusher_report_file_path, report)

            model_pusher_artifact = ModelPusherArtifact(
                is_model_pushed=True,
                model_pusher_report_file_path=cfg.model_pusher_report_file_path,
                pushed_model_file_path=cfg.best_model_file_path,
                archived_previous_model_file_path=archived_path,
                source_model_file_path=self.model_trainer_artifact.trained_model_file_path,
                mlflow_alias_set=mlflow_alias_set,
            )

            logging.info(f"Model pusher artifact: {model_pusher_artifact}")
            logging.info("Exited initiate_model_pusher method of ModelPusher class")

            return model_pusher_artifact

        except Exception as e:
            raise SocException(e, sys) from e
