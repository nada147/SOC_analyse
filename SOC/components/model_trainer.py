import os
import sys
from dataclasses import asdict

import numpy as np

# MLflow >= 3.x refuse par défaut le backend fichier plat (ex. "./mlruns", cf.
# MLFLOW_TRACKING_URI) : il est en mode "maintenance only" et lève une
# MlflowException à moins d'opt-in explicite. On reste sur le stockage fichier
# (simple, sans dépendance à un serveur/DB pour un usage local) plutôt que de
# migrer vers un backend sqlite -- il faut donc positionner cette variable
# d'environnement AVANT le premier appel mlflow. Sans ce fix, tout appel
# mlflow.set_experiment("./mlruns") lève une exception au tout premier essai.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import mlflow
import mlflow.sklearn
import optuna
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from optuna_integration.mlflow import MLflowCallback
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from SOC.entity.config_entity import ModelTrainerConfig
from SOC.entity.artifact_entity import (
    ClassificationMetricArtifact,
    DataTransformationArtifact,
    ModelTrainerArtifact,
)
from SOC.entity.estimator import SOCModel, TargetValueMapping, apply_decision_thresholds
from SOC.exception import SocException
from SOC.logger import logging
from SOC.constants import MODEL_TRAINER_SCORE_WEIGHTS
from SOC.utils.main_utils import (
    load_numpy_array_data,
    load_object,
    save_object,
    write_yaml_file,
)

# Instance unique réutilisée partout dans ce module : TargetValueMapping()
# n'a pas d'état par appel, seulement 3 constantes de classe.
_MAPPING = TargetValueMapping()


# ------------------------------------------------------------------
# Registre des modèles candidats : une entrée par modèle, chacune portant sa
# fonction de construction (import paresseux -- une librairie non installée
# ne casse que ce modèle-là) et son espace de recherche Optuna. build_model/
# suggest_hyperparameters ne sont alors plus que des lookups dans ce registre
# -- ajouter/retirer un modèle ne touche qu'un seul endroit.
# ------------------------------------------------------------------

def _build_catboost(p: dict, n_jobs: int, random_state: int):
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        iterations=p.get("iterations", 300),
        depth=p.get("depth", 6),
        learning_rate=p.get("learning_rate", 0.1),
        l2_leaf_reg=p.get("l2_leaf_reg", 3.0),
        loss_function="MultiClass",
        random_seed=random_state,
        thread_count=n_jobs,
        verbose=False,
        allow_writing_files=False,
    )


def _space_catboost(trial: "optuna.Trial") -> dict:
    return {
        "iterations": trial.suggest_int("iterations", 200, 400),
        "depth": trial.suggest_int("depth", 4, 7),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
    }


def _build_lightgbm(p: dict, n_jobs: int, random_state: int):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=p.get("n_estimators", 300),
        num_leaves=p.get("num_leaves", 31),
        learning_rate=p.get("learning_rate", 0.1),
        reg_lambda=p.get("reg_lambda", 0.0),
        subsample=p.get("subsample", 1.0),
        colsample_bytree=p.get("colsample_bytree", 1.0),
        objective="multiclass",
        random_state=random_state,
        n_jobs=n_jobs,
        verbosity=-1,
    )


def _space_lightgbm(trial: "optuna.Trial") -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 600),
        "num_leaves": trial.suggest_int("num_leaves", 15, 127),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
    }


def _build_xgboost(p: dict, n_jobs: int, random_state: int):
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=p.get("n_estimators", 300),
        max_depth=p.get("max_depth", 6),
        learning_rate=p.get("learning_rate", 0.1),
        reg_lambda=p.get("reg_lambda", 1.0),
        subsample=p.get("subsample", 1.0),
        colsample_bytree=p.get("colsample_bytree", 1.0),
        objective="multi:softprob",
        num_class=3,
        random_state=random_state,
        n_jobs=n_jobs,
        tree_method="hist",
        eval_metric="mlogloss",
    )


def _space_xgboost(trial: "optuna.Trial") -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 600),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
    }


def _build_random_forest(p: dict, n_jobs: int, random_state: int):
    # Réserve, non exposée à Optuna par défaut (MODEL_TRAINER_CANDIDATE_MODELS) :
    # trop gourmand en RAM sur une machine à 16 Go. Reste constructible ici au
    # cas où on la réactiverait sur une autre machine.
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(
        n_estimators=p.get("n_estimators", 300),
        max_depth=p.get("max_depth", None),
        min_samples_leaf=p.get("min_samples_leaf", 1),
        random_state=random_state,
        n_jobs=n_jobs,
    )


def _space_random_forest(trial: "optuna.Trial") -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 600),
        "max_depth": trial.suggest_int("max_depth", 4, 30),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
    }


_MODEL_SPECS = {
    "catboost": {"build": _build_catboost, "space": _space_catboost},
    "lightgbm": {"build": _build_lightgbm, "space": _space_lightgbm},
    "xgboost": {"build": _build_xgboost, "space": _space_xgboost},
    "random_forest": {"build": _build_random_forest, "space": _space_random_forest},
}


class ModelTrainer:
    """
    Sélectionne, entraîne et calibre le modèle de classification des alertes
    SOC (BenignPositive / FalsePositive / TruePositive).

    Étapes :
        1. Chargement des arrays transformés (train/test) + objet de préprocessing
        2. Split interne train/validation (stratifié) -- le test n'est jamais
           vu pendant la recherche d'hyperparamètres
        3. Recherche d'hyperparamètres en 2 phases (screening puis refinement),
           une étude Optuna indépendante par modèle candidat, avec un score
           composite sous contrainte dure (recall FalsePositive/BenignPositive)
        4. Réentraînement du meilleur modèle sur tout le train
        5. Ajustement post-hoc des seuils de décision (grid search sur la validation)
        6. Évaluation train/test avec les seuils ajustés
        7. SHAP (classe TruePositive) + matrice de confusion sur le test
        8. Tracking MLflow (run imbriqués par essai, run final, Model Registry)
        9. Sauvegarde du rapport et de l'objet SOCModel (préprocessing + modèle + seuils)
    """

    def __init__(
        self,
        data_transformation_artifact: DataTransformationArtifact,
        model_trainer_config: ModelTrainerConfig,
    ):
        """
        :param data_transformation_artifact:
            output reference of data transformation artifact stage
        :param model_trainer_config:
            configuration for model trainer
        """
        try:
            self.data_transformation_artifact = data_transformation_artifact
            self.model_trainer_config = model_trainer_config

        except Exception as e:
            raise SocException(e, sys) from e

    # ------------------------------------------------------------------
    # a) Construction des modèles (lookup dans _MODEL_SPECS)
    # ------------------------------------------------------------------

    @staticmethod
    def build_model(model_name: str, params: dict, n_jobs: int = 4, random_state: int = 42):
        """
        Construit un estimateur sklearn-compatible (predict_proba,
        sample_weight) pour l'un des modèles candidats (cf. _MODEL_SPECS).
        `n_jobs` n'est JAMAIS -1 ici : un -1 dupliquerait la mémoire par coeur
        pendant la recherche (plusieurs modèles/essais en jeu), là où un
        plafond explicite garde l'empreinte prévisible.
        """
        try:
            if model_name not in _MODEL_SPECS:
                raise ValueError(f"Unknown model_name: {model_name}")
            return _MODEL_SPECS[model_name]["build"](params or {}, n_jobs, random_state)

        except Exception as e:
            raise SocException(e, sys) from e

    @staticmethod
    def suggest_hyperparameters(trial: "optuna.Trial", model_name: str) -> dict:
        """Espace de recherche Optuna propre à chaque modèle candidat (cf. _MODEL_SPECS)."""
        try:
            if model_name not in _MODEL_SPECS:
                raise ValueError(f"Unknown model_name: {model_name}")
            return _MODEL_SPECS[model_name]["space"](trial)

        except Exception as e:
            raise SocException(e, sys) from e

    # ------------------------------------------------------------------
    # Pondération des classes (boost TruePositive)
    # ------------------------------------------------------------------

    @staticmethod
    def get_class_weights(y: np.ndarray, tp_boost: float = 1.0) -> dict:
        """
        Method Name :
            get_class_weights

        Description :
            Poids racine-carrée inverse de fréquence (moins agressif qu'un
            inverse de fréquence pur : réduit l'écart de poids entre classes
            majoritaire/minoritaire, ce qui limite l'effondrement du recall
            des classes majoritaires -- exactement la contrainte métier du
            projet), puis boosté sur la classe TruePositive par `tp_boost`.

        Output :
            dict {classe_encodée: poids}, normalisé pour que la moyenne des
            poids (pondérée par fréquence) reste proche de 1.
        """
        try:
            classes, counts = np.unique(y, return_counts=True)
            freq = counts / counts.sum()
            inv_sqrt = 1.0 / np.sqrt(freq)
            normalized = inv_sqrt / inv_sqrt.sum() * len(classes)

            weights = {int(c): float(w) for c, w in zip(classes, normalized)}
            if _MAPPING.TruePositive in weights:
                weights[_MAPPING.TruePositive] *= tp_boost

            return weights

        except Exception as e:
            raise SocException(e, sys) from e

    @staticmethod
    def build_sample_weight(y: np.ndarray, tp_boost: float = 1.0) -> np.ndarray:
        """
        `get_class_weights` + application vectorisée (pas de liste Python
        construite ligne à ligne) : les classes encodées sont de petits
        entiers contigus (0, 1, 2), donc un lookup array + fancy-indexing
        numpy remplace une boucle Python sur potentiellement ~1,36M lignes --
        appelé une fois par essai Optuna (jusqu'à une centaine d'essais) et
        pour les réentraînements finaux.
        """
        try:
            class_weights = ModelTrainer.get_class_weights(y, tp_boost)
            lookup = np.array([class_weights[c] for c in range(max(class_weights) + 1)])
            return lookup[y.astype(int)]

        except Exception as e:
            raise SocException(e, sys) from e

    # ------------------------------------------------------------------
    # b) Score composite avec contrainte dure
    # ------------------------------------------------------------------

    @staticmethod
    def composite_score(y_true: np.ndarray, y_pred: np.ndarray) -> ClassificationMetricArtifact:
        """
        Method Name :
            composite_score

        Description :
            Score composite (f1_macro / tp_recall / fp_recall, pondérés par
            MODEL_TRAINER_SCORE_WEIGHTS) SANS la pénalité de contrainte
            (cf. `apply_constraint_penalty` pour la version utilisée comme
            objectif Optuna / critère de sélection de seuils).

        Output :
            ClassificationMetricArtifact
        """
        try:
            labels = [_MAPPING.BenignPositive, _MAPPING.FalsePositive, _MAPPING.TruePositive]

            f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
            accuracy = accuracy_score(y_true, y_pred)
            recalls = recall_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
            precisions = precision_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
            benign_recall, fp_recall, tp_recall = recalls
            _, fp_precision, tp_precision = precisions

            weights = MODEL_TRAINER_SCORE_WEIGHTS
            composite = (
                weights["f1_macro"] * f1_macro
                + weights["tp_recall"] * tp_recall
                + weights["fp_recall"] * fp_recall
            )

            return ClassificationMetricArtifact(
                f1_macro=float(f1_macro),
                accuracy=float(accuracy),
                tp_recall=float(tp_recall),
                tp_precision=float(tp_precision),
                fp_recall=float(fp_recall),
                fp_precision=float(fp_precision),
                benign_recall=float(benign_recall),
                composite_score=float(composite),
            )

        except Exception as e:
            raise SocException(e, sys) from e

    def apply_constraint_penalty(self, metric: ClassificationMetricArtifact) -> float:
        """
        Method Name :
            apply_constraint_penalty

        Description :
            Applique la contrainte dure de protection (recall FalsePositive
            / BenignPositive) au score composite : PAS une simple moyenne
            pondérée -- chaque plancher violé retranche au moins
            MODEL_TRAINER_CONSTRAINT_PENALTY (0.5) au score, plus un terme
            proportionnel au dépassement relatif. Comme composite_score est
            borné dans [0, 1], une seule violation fait chuter le score sous
            0.5 : un modèle "safe" (constraints respectées) avec un score
            composite même modeste (ex. 0.55) passera toujours devant un
            modèle qui sur-prédit TruePositive au détriment du reste, même si
            son score composite brut était plus élevé (ex. 0.75).

        Output :
            float, utilisé comme objectif Optuna et comme critère de sélection
            des seuils de décision.
        """
        try:
            cfg = self.model_trainer_config
            penalty = 0.0

            if metric.fp_recall < cfg.min_fp_recall:
                deficit = (cfg.min_fp_recall - metric.fp_recall) / cfg.min_fp_recall
                penalty += cfg.constraint_penalty * (1.0 + deficit)

            if metric.benign_recall < cfg.min_benign_recall:
                deficit = (cfg.min_benign_recall - metric.benign_recall) / cfg.min_benign_recall
                penalty += cfg.constraint_penalty * (1.0 + deficit)

            return metric.composite_score - penalty

        except Exception as e:
            raise SocException(e, sys) from e

    # ------------------------------------------------------------------
    # c) Recherche en 2 phases
    # ------------------------------------------------------------------

    def _build_mlflow_callback(self) -> MLflowCallback:
        try:
            return MLflowCallback(
                tracking_uri=self.model_trainer_config.mlflow_tracking_uri,
                metric_name="objective_score",
                create_experiment=False,
                mlflow_kwargs={"nested": True},
            )
        except Exception as e:
            raise SocException(e, sys) from e

    def _make_objective(
        self,
        model_name: str,
        phase: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ):
        """
        Construit la fonction objectif Optuna d'un essai (un modèle, une
        phase) : tire les hyperparamètres + `tp_boost`, entraîne avec les
        poids de classe correspondants, évalue sur la validation avec la
        contrainte dure. Journalise aussi le détail (composite_score brut,
        recalls) comme métriques MLflow du run imbriqué de l'essai (le run
        imbriqué lui-même est ouvert par `MLflowCallback.track_in_mlflow()`,
        cf. `_run_phase`).
        """
        def objective(trial: "optuna.Trial") -> float:
            try:
                cfg = self.model_trainer_config

                params = self.suggest_hyperparameters(trial, model_name)
                tp_boost = trial.suggest_float(
                    "tp_boost", cfg.tp_boost_range[0], cfg.tp_boost_range[1]
                )
                sample_weight = self.build_sample_weight(y_train, tp_boost)

                model = self.build_model(
                    model_name, params, n_jobs=cfg.n_jobs, random_state=cfg.random_state
                )
                model.fit(X_train, y_train, sample_weight=sample_weight)

                y_pred = np.asarray(model.predict(X_val)).reshape(-1).astype(int)
                metric = self.composite_score(y_val, y_pred)
                constrained_score = self.apply_constraint_penalty(metric)

                trial.set_user_attr("composite_score", metric.composite_score)
                trial.set_user_attr("tp_recall", metric.tp_recall)
                trial.set_user_attr("fp_recall", metric.fp_recall)
                trial.set_user_attr("benign_recall", metric.benign_recall)

                if mlflow.active_run() is not None:
                    mlflow.set_tag("phase", phase)
                    mlflow.set_tag("model_name", model_name)
                    mlflow.log_metric("composite_score", metric.composite_score)
                    mlflow.log_metric("tp_recall", metric.tp_recall)
                    mlflow.log_metric("fp_recall", metric.fp_recall)
                    mlflow.log_metric("benign_recall", metric.benign_recall)

                return constrained_score

            except Exception as e:
                raise SocException(e, sys) from e

        return objective

    def _run_phase(
        self,
        model_names: list,
        n_trials: int,
        phase: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> list:
        """
        Une étude Optuna INDÉPENDANTE par modèle de `model_names`, budget
        `n_trials` égal pour chacun -- partagé par les 2 phases (screening :
        tous les candidats, budget modeste ; refinement : les finalistes
        seulement, budget large), qui ne diffèrent que par ces 2 paramètres
        (cf. `search_hyperparameters`).

        Output :
            liste de dicts {"model_name", "score", "params", "composite_score"},
            triée par score (avec contrainte) décroissant.
        """
        try:
            results = []

            for model_name in model_names:
                logging.info(f"[{phase}] {model_name} : {n_trials} essais...")

                study = optuna.create_study(direction="maximize", study_name=f"{phase}_{model_name}")
                objective = self._make_objective(model_name, phase, X_train, y_train, X_val, y_val)
                mlflc = self._build_mlflow_callback()
                tracked_objective = mlflc.track_in_mlflow()(objective)

                study.optimize(tracked_objective, n_trials=n_trials, callbacks=[mlflc])

                results.append({
                    "model_name": model_name,
                    "score": float(study.best_value),
                    "params": dict(study.best_trial.params),
                    "composite_score": study.best_trial.user_attrs.get("composite_score"),
                })
                logging.info(f"[{phase}] {model_name} : meilleur score {study.best_value:.4f}")

            results.sort(key=lambda r: r["score"], reverse=True)
            return results

        except Exception as e:
            raise SocException(e, sys) from e

    def search_hyperparameters(
        self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray
    ) -> dict:
        """
        Orchestration MLflow des 2 phases : un run parent "hyperparameter_search",
        chaque essai (des 2 phases) journalisé comme run imbriqué. Le meilleur
        résultat TOUTES PHASES CONFONDUES (screening + refinement, pas
        seulement le meilleur de refinement) devient le modèle final -- au cas
        où, par malchance sur le budget élargi, aucun essai de refinement ne
        dépasserait le meilleur essai de screening.

        Output :
            dict {"best_model_name", "best_params", "best_score",
            "screening_results", "refinement_results", "mlflow_run_id"}.
        """
        try:
            cfg = self.model_trainer_config
            mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
            mlflow.set_experiment(cfg.mlflow_experiment_name)

            with mlflow.start_run(run_name="hyperparameter_search") as parent_run:
                logging.info(
                    f"Phase 1 (screening) : {len(cfg.candidate_models)} modèles candidats x "
                    f"{cfg.screening_trials_per_model} essais chacun : {cfg.candidate_models}"
                )
                screening_results = self._run_phase(
                    cfg.candidate_models, cfg.screening_trials_per_model, "screening",
                    X_train, y_train, X_val, y_val,
                )

                finalist_names = [r["model_name"] for r in screening_results[: cfg.n_finalists]]
                logging.info(
                    f"Phase 2 (refinement) : {cfg.n_finalists} finalistes retenus "
                    f"{finalist_names}, {cfg.refinement_trials} essais chacun"
                )
                refinement_results = self._run_phase(
                    finalist_names, cfg.refinement_trials, "refinement",
                    X_train, y_train, X_val, y_val,
                )

                all_results = sorted(
                    screening_results + refinement_results, key=lambda r: r["score"], reverse=True
                )
                best = all_results[0]

                mlflow.log_param("best_model_name", best["model_name"])
                mlflow.log_params({f"best_{k}": v for k, v in best["params"].items()})
                mlflow.log_metric("best_score", best["score"])

                result = {
                    "best_model_name": best["model_name"],
                    "best_params": best["params"],
                    "best_score": best["score"],
                    "screening_results": screening_results,
                    "refinement_results": refinement_results,
                    "mlflow_run_id": parent_run.info.run_id,
                }

            return result

        except Exception as e:
            raise SocException(e, sys) from e

    # ------------------------------------------------------------------
    # d) Ajustement des seuils de décision post-hoc
    # ------------------------------------------------------------------

    def tune_decision_thresholds(self, model, X_val: np.ndarray, y_val: np.ndarray) -> tuple:
        """
        Method Name :
            tune_decision_thresholds

        Description :
            Grid search sur MODEL_TRAINER_THRESHOLD_GRID_FP x
            MODEL_TRAINER_THRESHOLD_GRID_TP : chaque combinaison pondère la
            probabilité prédite des classes FalsePositive/TruePositive avant
            argmax (le multiplicateur de BenignPositive reste fixé à 1.0 --
            aucun grid n'est spécifié pour cette classe, elle sert de
            référence), via `apply_decision_thresholds` (même fonction que
            `SOCModel.predict` et l'évaluation finale, cf.
            `initiate_model_trainer`). Le score composite AVEC contrainte
            (même critère que la recherche d'hyperparamètres) départage les
            combinaisons.

        Output :
            (best_thresholds: dict {classe_encodée: multiplicateur},
             best_metric: ClassificationMetricArtifact sur la validation avec
             ces seuils).
        """
        try:
            cfg = self.model_trainer_config
            probabilities = model.predict_proba(X_val)
            n_classes = probabilities.shape[1]

            best_score = -np.inf
            best_thresholds = {c: 1.0 for c in range(n_classes)}
            best_metric = None

            for fp_mult in cfg.threshold_grid_fp:
                for tp_mult in cfg.threshold_grid_tp:
                    candidate_thresholds = {
                        **best_thresholds,
                        _MAPPING.FalsePositive: fp_mult,
                        _MAPPING.TruePositive: tp_mult,
                    }
                    y_pred = apply_decision_thresholds(probabilities, candidate_thresholds)

                    metric = self.composite_score(y_val, y_pred)
                    score = self.apply_constraint_penalty(metric)

                    if score > best_score:
                        best_score = score
                        best_thresholds = candidate_thresholds
                        best_metric = metric

            logging.info(
                f"Seuils de décision retenus : {best_thresholds} (score contraint={best_score:.4f})"
            )

            return best_thresholds, best_metric

        except Exception as e:
            raise SocException(e, sys) from e

    # ------------------------------------------------------------------
    # e) SHAP
    # ------------------------------------------------------------------

    def generate_shap_summary(
        self, model, X_sample: np.ndarray, feature_names: list, output_path: str
    ) -> None:
        """
        Summary plot SHAP (shap.TreeExplainer) sur la classe TruePositive,
        calculé sur un échantillon (MODEL_TRAINER_SHAP_SAMPLE_SIZE lignes,
        pas tout le test) pour rester léger en mémoire/temps.
        """
        try:
            cfg = self.model_trainer_config

            n = X_sample.shape[0]
            sample_size = min(cfg.shap_sample_size, n)
            if n > sample_size:
                rng = np.random.default_rng(cfg.random_state)
                idx = rng.choice(n, size=sample_size, replace=False)
                X_sample = X_sample[idx]

            logging.info(f"Calcul SHAP sur un échantillon de {X_sample.shape[0]} lignes...")
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample)

            # Selon la version de shap et le type de modèle, shap_values est soit
            # une liste (une matrice (n, features) par classe), soit un array
            # (n, features, classes) -- on normalise vers la matrice de la classe
            # TruePositive dans les deux cas.
            if isinstance(shap_values, list):
                tp_shap_values = shap_values[_MAPPING.TruePositive]
            elif shap_values.ndim == 3:
                tp_shap_values = shap_values[:, :, _MAPPING.TruePositive]
            else:
                tp_shap_values = shap_values

            plt.figure()
            shap.summary_plot(tp_shap_values, X_sample, feature_names=feature_names, show=False)
            plt.title("SHAP summary - classe TruePositive")
            plt.tight_layout()

            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            plt.savefig(output_path, dpi=150)
            plt.close()

            logging.info(f"SHAP summary plot (classe TruePositive) sauvegardé : {output_path}")

        except Exception as e:
            raise SocException(e, sys) from e

    # ------------------------------------------------------------------
    # f) Matrice de confusion
    # ------------------------------------------------------------------

    def plot_confusion_matrix_heatmap(
        self, y_true: np.ndarray, y_pred: np.ndarray, output_path: str
    ) -> None:
        try:
            reverse_mapping = _MAPPING.reverse_mapping()
            ordered_classes = sorted(reverse_mapping.keys())
            labels = [reverse_mapping[c] for c in ordered_classes]

            cm = confusion_matrix(y_true, y_pred, labels=ordered_classes)

            plt.figure(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
            plt.xlabel("Prédit")
            plt.ylabel("Réel")
            plt.title("Matrice de confusion (test)")
            plt.tight_layout()

            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            plt.savefig(output_path, dpi=150)
            plt.close()

            logging.info(f"Matrice de confusion sauvegardée : {output_path}")

        except Exception as e:
            raise SocException(e, sys) from e

    # ------------------------------------------------------------------
    # h) Orchestration
    # ------------------------------------------------------------------

    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        """
        Method Name :
            initiate_model_trainer

        Description :
            Charge les arrays transformés, sépare une validation interne du
            train (le test reste intouché jusqu'à l'évaluation finale), lance
            la recherche d'hyperparamètres en 2 phases, réentraîne le meilleur
            modèle sur tout le train, ajuste les seuils de décision, évalue,
            génère les diagnostics (SHAP, matrice de confusion), journalise
            tout dans MLflow (y compris le Model Registry) et sauvegarde le
            rapport + l'objet SOCModel prêt pour l'inférence.

        Output :
            ModelTrainerArtifact

        On Failure :
            Write an exception log and raise an exception.
        """
        logging.info("Entered initiate_model_trainer method of ModelTrainer class")

        try:
            cfg = self.model_trainer_config

            # --- 1. Chargement des arrays transformés + objet de préprocessing ---
            train_arr = load_numpy_array_data(self.data_transformation_artifact.transformed_train_file_path)
            test_arr = load_numpy_array_data(self.data_transformation_artifact.transformed_test_file_path)
            preprocessing_object = load_object(self.data_transformation_artifact.transformed_object_file_path)

            X_train_full = train_arr[:, :-1]
            y_train_full = train_arr[:, -1].astype(int)
            X_test = test_arr[:, :-1]
            y_test = test_arr[:, -1].astype(int)

            # --- 2. Split interne train/validation (stratifié) ---
            X_train, X_val, y_train, y_val = train_test_split(
                X_train_full,
                y_train_full,
                test_size=cfg.validation_size,
                stratify=y_train_full,
                random_state=cfg.random_state,
            )
            logging.info(
                f"Split train/val/test : train={X_train.shape}, val={X_val.shape}, test={X_test.shape}"
            )

            # --- 3. Recherche d'hyperparamètres en 2 phases ---
            search_result = self.search_hyperparameters(X_train, y_train, X_val, y_val)

            best_model_name = search_result["best_model_name"]
            best_params = {k: v for k, v in search_result["best_params"].items() if k != "tp_boost"}
            best_tp_boost = search_result["best_params"].get("tp_boost", 1.0)

            logging.info(
                f"Modèle retenu : {best_model_name} "
                f"(score recherche={search_result['best_score']:.4f}, tp_boost={best_tp_boost:.3f})"
            )

            # --- 4. Réentraînement du meilleur modèle sur tout le train (train+val) ---
            final_model = self.build_model(
                best_model_name, best_params, n_jobs=cfg.n_jobs, random_state=cfg.random_state
            )
            final_model.fit(
                X_train_full, y_train_full,
                sample_weight=self.build_sample_weight(y_train_full, best_tp_boost),
            )

            # --- 5. Ajustement des seuils de décision sur la validation ---
            # Choix : le modèle utilisé pour choisir les seuils est réentraîné
            # sur train SEUL (pas train+val), pour ne pas ajuster les seuils
            # avec un modèle qui a déjà mémorisé la validation.
            threshold_model = self.build_model(
                best_model_name, best_params, n_jobs=cfg.n_jobs, random_state=cfg.random_state
            )
            threshold_model.fit(
                X_train, y_train,
                sample_weight=self.build_sample_weight(y_train, best_tp_boost),
            )

            decision_thresholds, val_metric_artifact = self.tune_decision_thresholds(
                threshold_model, X_val, y_val
            )

            # --- 6. Évaluation avec les seuils ajustés : train complet + test ---
            y_train_pred = apply_decision_thresholds(final_model.predict_proba(X_train_full), decision_thresholds)
            y_test_pred = apply_decision_thresholds(final_model.predict_proba(X_test), decision_thresholds)

            train_metric_artifact = self.composite_score(y_train_full, y_train_pred)
            test_metric_artifact = self.composite_score(y_test, y_test_pred)

            logging.info(f"Métriques train : {train_metric_artifact}")
            logging.info(f"Métriques test  : {test_metric_artifact}")

            # --- 7. SHAP + matrice de confusion sur le test ---
            try:
                feature_names = list(preprocessing_object["column_transformer"].get_feature_names_out())
            except Exception:
                feature_names = [f"f{i}" for i in range(X_test.shape[1])]

            self.generate_shap_summary(final_model, X_test, feature_names, cfg.shap_plot_file_path)
            self.plot_confusion_matrix_heatmap(y_test, y_test_pred, cfg.confusion_matrix_file_path)

            # --- 8. Tracking MLflow : run final (hyperparamètres, métriques, artefacts, registry) ---
            mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
            mlflow.set_experiment(cfg.mlflow_experiment_name)

            with mlflow.start_run(run_name="final_model") as final_run:
                mlflow.log_param("model_name", best_model_name)
                mlflow.log_params(best_params)
                mlflow.log_param("tp_boost", best_tp_boost)
                mlflow.log_params({f"threshold_class_{c}": v for c, v in decision_thresholds.items()})
                mlflow.set_tag("hyperparameter_search_run_id", search_result["mlflow_run_id"])

                for prefix, metric in [("train", train_metric_artifact), ("test", test_metric_artifact)]:
                    mlflow.log_metrics({f"{prefix}_{k}": v for k, v in asdict(metric).items()})

                mlflow.log_artifact(cfg.shap_plot_file_path)
                mlflow.log_artifact(cfg.confusion_matrix_file_path)

                mlflow.sklearn.log_model(
                    final_model, artifact_path="model", registered_model_name="soc_alert_classifier"
                )

                mlflow_run_id = final_run.info.run_id

            # --- 9. Rapport YAML complet ---
            decision_thresholds_report = {str(k): v for k, v in decision_thresholds.items()}
            report = {
                "best_model_name": best_model_name,
                "best_hyperparameters": best_params,
                "tp_boost": float(best_tp_boost),
                "decision_thresholds": decision_thresholds_report,
                "screening_results": search_result["screening_results"],
                "refinement_results": search_result["refinement_results"],
                "train_metrics": asdict(train_metric_artifact),
                "validation_metrics_at_threshold_tuning": asdict(val_metric_artifact),
                "test_metrics": asdict(test_metric_artifact),
                "mlflow_final_run_id": mlflow_run_id,
                "mlflow_hyperparameter_search_run_id": search_result["mlflow_run_id"],
            }
            write_yaml_file(cfg.model_trainer_report_file_path, report)

            # --- 10. Sauvegarde de l'objet SOCModel (préprocessing + modèle + seuils) ---
            soc_model = SOCModel(
                preprocessing_object=preprocessing_object,
                trained_model_object=final_model,
                decision_thresholds=decision_thresholds,
            )
            save_object(cfg.trained_model_file_path, soc_model)

            model_trainer_artifact = ModelTrainerArtifact(
                trained_model_file_path=cfg.trained_model_file_path,
                best_model_name=best_model_name,
                best_hyperparameters=best_params,
                decision_thresholds=decision_thresholds_report,
                train_metric_artifact=train_metric_artifact,
                test_metric_artifact=test_metric_artifact,
                mlflow_run_id=mlflow_run_id,
            )

            logging.info(f"Model trainer artifact: {model_trainer_artifact}")
            logging.info("Exited initiate_model_trainer method of ModelTrainer class")

            return model_trainer_artifact

        except Exception as e:
            raise SocException(e, sys) from e
