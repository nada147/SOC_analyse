import os
import sys
from dataclasses import asdict

import mlflow

from SOC.components.data_transformation import DataTransformation
from SOC.components.model_trainer import ModelTrainer
from SOC.entity.config_entity import ModelEvaluationConfig, ModelTrainerConfig
from SOC.entity.artifact_entity import (
    ClassificationMetricArtifact,
    DataValidationArtifact,
    ModelEvaluationArtifact,
    ModelTrainerArtifact,
)
from SOC.entity.estimator import SOCModel, TargetValueMapping
from SOC.exception import SocException
from SOC.logger import logging
from SOC.constants import TARGET_COLUMN
from SOC.utils.main_utils import load_object, write_yaml_file


class ModelEvaluation:
    """
    Compare le modèle CHALLENGER (produit par ModelTrainer sur ce run) au
    modèle CHAMPION actuellement accepté (le dernier modèle que ModelPusher a
    déployé à `ModelEvaluationConfig.best_model_file_path`), et décide si le
    challenger doit le remplacer.

    Choix méthodologique -- comparaison sur les alertes BRUTES, pas sur les
    arrays déjà transformés :
        Le champion et le challenger peuvent avoir été entraînés avec des
        versions différentes de `DataTransformation` (nouvelles features,
        bucketing différent, colonnes élaguées...). Si on les comparait sur
        le même `test.npy`, on comparerait en réalité deux espaces de
        features différents pour le champion -- silencieusement faux, un
        pickle de ColumnTransformer chargé sur les mauvaises colonnes ne
        lève pas forcément d'erreur, il donne juste des prédictions
        n'importe quoi. Chaque `SOCModel` (champion et challenger) embarque
        son propre objet de préprocessing (cf. `SOCModel.predict`) : en
        repartant des alertes de test BRUTES (`build_alert_level`, un seul
        appel, ~1 min sur le vrai jeu de test) et en laissant chaque modèle
        appliquer SA PROPRE transformation, la comparaison reste valide même
        si la transformation a évolué entre les deux entraînements.

    Critère d'acceptation -- pas une simple comparaison d'accuracy :
        1. Bootstrap : aucun champion -> le challenger est accepté d'office
           (premier modèle du projet).
        2. Score composite CONTRAINT (`ModelTrainer.composite_score` +
           `apply_constraint_penalty`, le MÊME critère business que la
           recherche d'hyperparamètres -- pas une variante réinventée ici) :
           le challenger doit gagner au moins `change_threshold` pour être
           accepté (évite de remplacer le champion pour une différence qui
           n'est que du bruit d'entraînement).
        3. Garde-fou métier secondaire : même si le score composite global
           s'améliore, un challenger qui perd plus de `max_tp_recall_drop`
           de recall TruePositive est refusé -- la mission première du
           modèle (ne pas manquer de vraies menaces) ne se négocie pas
           contre un gain ailleurs.
    """

    def __init__(
        self,
        data_validation_artifact: DataValidationArtifact,
        model_trainer_artifact: ModelTrainerArtifact,
        model_evaluation_config: ModelEvaluationConfig,
        model_trainer_config: ModelTrainerConfig = None,
    ):
        """
        :param data_validation_artifact:
            output reference of data validation artifact stage (fournit le
            jeu de test brut, identique à celui utilisé par data_transformation)
        :param model_trainer_artifact:
            output reference of model trainer artifact stage (le challenger)
        :param model_evaluation_config:
            configuration for model evaluation
        :param model_trainer_config:
            configuration réutilisée uniquement pour ses constantes de score
            (poids, planchers de recall...) -- garantit que ModelEvaluation
            juge un modèle "acceptable" avec EXACTEMENT le même critère que
            ModelTrainer l'a utilisé pour le sélectionner. Par défaut, une
            config neuve (mêmes constantes projet).
        """
        try:
            self.data_validation_artifact = data_validation_artifact
            self.model_trainer_artifact = model_trainer_artifact
            self.model_evaluation_config = model_evaluation_config

            # Pas de recherche d'hyperparamètres ici : ModelTrainer n'est
            # instancié que pour réutiliser composite_score/apply_constraint_penalty
            # (le seul endroit du projet qui définit "modèle acceptable"), pas
            # pour entraîner -- data_transformation_artifact=None est donc sûr,
            # aucune méthode utilisée ne le lit.
            self._scorer = ModelTrainer(
                data_transformation_artifact=None,
                model_trainer_config=model_trainer_config or ModelTrainerConfig(),
            )

        except Exception as e:
            raise SocException(e, sys) from e

    def load_champion_model(self) -> SOCModel:
        """
        Method Name :
            load_champion_model

        Description :
            Charge le modèle actuellement accepté depuis l'emplacement fixe
            `ModelEvaluationConfig.best_model_file_path` (écrit par
            ModelPusher). Absent au premier run du projet -> cas bootstrap.

        Output :
            SOCModel du champion, ou None si aucun n'existe encore.
        """
        try:
            path = self.model_evaluation_config.best_model_file_path
            if not os.path.exists(path):
                logging.info(
                    "Aucun modèle champion trouvé "
                    f"({path}) -- premier modèle du projet, accepté par défaut."
                )
                return None
            return load_object(path)

        except Exception as e:
            raise SocException(e, sys) from e

    def build_raw_test_set(self) -> tuple:
        """
        Method Name :
            build_raw_test_set

        Description :
            Reconstruit les alertes de test BRUTES (niveau alerte, avant
            feature engineering -- même contrat d'entrée que
            `SOCModel.predict`) à partir du fichier validé
            (`data_validation_artifact.valid_test_file_path`), le même que
            celui utilisé par `data_transformation` : champion et challenger
            sont donc comparés sur exactement le jeu de test jamais vu à
            l'entraînement, pas un échantillon différent.

        Output :
            (raw_test_df, y_true) : DataFrame brut, array d'entiers encodés
            (cf. TargetValueMapping). Les lignes à cible non mappable sont
            écartées (même règle que data_transformation).
        """
        try:
            raw_test_df = DataTransformation.build_alert_level(
                self.data_validation_artifact.valid_test_file_path
            )

            target_mapping = TargetValueMapping()._asdict()
            y_true = raw_test_df[TARGET_COLUMN].map(target_mapping)

            n_unmapped = y_true.isna().sum()
            if n_unmapped:
                logging.warning(
                    f"{n_unmapped} alertes de test ont une cible non mappée, écartées"
                )

            valid = y_true.notna()
            raw_test_df = raw_test_df[valid].reset_index(drop=True)
            y_true = y_true[valid].astype(int).values

            return raw_test_df, y_true

        except Exception as e:
            raise SocException(e, sys) from e

    def evaluate_model(self, model: SOCModel, raw_test_df, y_true) -> ClassificationMetricArtifact:
        """
        Prédit avec `model.predict` (préprocessing propre au modèle inclus)
        puis note avec `ModelTrainer.composite_score` -- le même calcul de
        métriques que celui utilisé pendant l'entraînement, pour que les
        chiffres du champion et du challenger soient directement comparables
        entre eux ET avec ceux du rapport de ModelTrainer.
        """
        try:
            y_pred = model.predict(raw_test_df)
            return ModelTrainer.composite_score(y_true, y_pred)

        except Exception as e:
            raise SocException(e, sys) from e

    def initiate_model_evaluation(self) -> ModelEvaluationArtifact:
        """
        Method Name :
            initiate_model_evaluation

        Description :
            Charge le challenger et le champion (si un existe déjà), les
            évalue tous les deux sur le même jeu de test brut, applique la
            règle d'acceptation (cf. docstring de la classe), journalise la
            décision dans MLflow et sauvegarde un rapport YAML.

            Ne déploie RIEN : `initiate_model_evaluation` ne fait que juger ;
            c'est ModelPusher (étape suivante du pipeline) qui, sur la base
            de `ModelEvaluationArtifact.is_model_accepted`, copiera le
            challenger vers `best_model_file_path` pour en faire le nouveau
            champion.

        Output :
            ModelEvaluationArtifact

        On Failure :
            Write an exception log and raise an exception.
        """
        logging.info("Entered initiate_model_evaluation method of ModelEvaluation class")

        try:
            cfg = self.model_evaluation_config

            challenger = load_object(self.model_trainer_artifact.trained_model_file_path)
            champion = self.load_champion_model()

            raw_test_df, y_true = self.build_raw_test_set()

            challenger_metric = self.evaluate_model(challenger, raw_test_df, y_true)
            challenger_score = self._scorer.apply_constraint_penalty(challenger_metric)

            if champion is None:
                # Bootstrap : pas de référence -> le challenger devient le
                # champion d'office. Convention : score de référence à 0.0,
                # donc changed_score == challenger_score (un gain "depuis rien").
                is_accepted = True
                rejection_reason = None
                champion_metric = None
                champion_score = 0.0

            else:
                champion_metric = self.evaluate_model(champion, raw_test_df, y_true)
                champion_score = self._scorer.apply_constraint_penalty(champion_metric)

                score_gain = challenger_score - champion_score
                tp_recall_drop = champion_metric.tp_recall - challenger_metric.tp_recall

                if tp_recall_drop > cfg.max_tp_recall_drop:
                    is_accepted = False
                    rejection_reason = (
                        f"Recall TruePositive en baisse de {tp_recall_drop:.4f} "
                        f"(plancher : {cfg.max_tp_recall_drop}), même si le score "
                        f"composite s'améliore -- refusé pour protéger la mission "
                        f"première du modèle (ne pas manquer de vraies menaces)."
                    )
                elif score_gain < cfg.change_threshold:
                    is_accepted = False
                    rejection_reason = (
                        f"Gain de score composite contraint ({score_gain:.4f}) sous "
                        f"le seuil minimal ({cfg.change_threshold}) -- pas assez net "
                        f"pour remplacer le champion actuel."
                    )
                else:
                    is_accepted = True
                    rejection_reason = None

            changed_score = challenger_score - champion_score

            logging.info(
                f"Challenger {'ACCEPTÉ' if is_accepted else 'REFUSÉ'} "
                f"(score challenger={challenger_score:.4f}, "
                f"score champion={champion_score:.4f}, delta={changed_score:.4f})"
                + (f" -- {rejection_reason}" if rejection_reason else "")
            )

            # --- Rapport YAML ---
            report = {
                "is_model_accepted": is_accepted,
                "rejection_reason": rejection_reason,
                "changed_score": float(changed_score),
                "change_threshold": cfg.change_threshold,
                "max_tp_recall_drop": cfg.max_tp_recall_drop,
                "challenger": {
                    "model_file_path": self.model_trainer_artifact.trained_model_file_path,
                    "model_name": self.model_trainer_artifact.best_model_name,
                    "constrained_score": float(challenger_score),
                    "metrics": asdict(challenger_metric),
                },
                "champion": (
                    None if champion is None else {
                        "model_file_path": cfg.best_model_file_path,
                        "constrained_score": float(champion_score),
                        "metrics": asdict(champion_metric),
                    }
                ),
            }
            write_yaml_file(cfg.evaluation_report_file_path, report)

            # --- MLflow : trace la décision dans la même expérience que ModelTrainer ---
            trainer_cfg = self._scorer.model_trainer_config
            mlflow.set_tracking_uri(trainer_cfg.mlflow_tracking_uri)
            mlflow.set_experiment(trainer_cfg.mlflow_experiment_name)

            with mlflow.start_run(run_name="model_evaluation") as run:
                mlflow.set_tag("is_model_accepted", str(is_accepted))
                if rejection_reason:
                    mlflow.set_tag("rejection_reason", rejection_reason)

                mlflow.log_metrics({f"challenger_{k}": v for k, v in asdict(challenger_metric).items()})
                mlflow.log_metric("challenger_constrained_score", challenger_score)
                if champion is not None:
                    mlflow.log_metrics({f"champion_{k}": v for k, v in asdict(champion_metric).items()})
                    mlflow.log_metric("champion_constrained_score", champion_score)
                mlflow.log_metric("changed_score", changed_score)

                mlflow.log_artifact(cfg.evaluation_report_file_path)
                mlflow_run_id = run.info.run_id

            model_evaluation_artifact = ModelEvaluationArtifact(
                is_model_accepted=is_accepted,
                changed_score=float(changed_score),
                trained_model_file_path=self.model_trainer_artifact.trained_model_file_path,
                trained_model_metric=challenger_metric,
                evaluation_report_file_path=cfg.evaluation_report_file_path,
                best_model_file_path=(cfg.best_model_file_path if champion is not None else None),
                best_model_metric=champion_metric,
                rejection_reason=rejection_reason,
                mlflow_run_id=mlflow_run_id,
            )

            logging.info(f"Model evaluation artifact: {model_evaluation_artifact}")
            logging.info("Exited initiate_model_evaluation method of ModelEvaluation class")

            return model_evaluation_artifact

        except Exception as e:
            raise SocException(e, sys) from e
