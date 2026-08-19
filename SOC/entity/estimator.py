import sys

import numpy as np
from pandas import DataFrame

from SOC.exception import SocException
from SOC.logger import logging
from SOC.utils.feature_pipeline import apply_full_preprocessing


class TargetValueMapping:
    """
    Mapping de la cible `IncidentGrade` vers un entier.

    L'ordre (alphabétique) est identique à celui produit par
    sklearn.preprocessing.LabelEncoder lors du feature engineering
    exploratoire (notebook 2) : BenignPositive=0, FalsePositive=1,
    TruePositive=2. Conserver cet ordre garantit que les modèles
    entraînés sur le notebook et sur le pipeline de production
    utilisent le même encodage.
    """

    def __init__(self):
        self.BenignPositive: int = 0
        self.FalsePositive: int = 1
        self.TruePositive: int = 2

    def _asdict(self):
        return self.__dict__

    def reverse_mapping(self):
        mapping_response = self._asdict()
        return dict(zip(mapping_response.values(), mapping_response.keys()))


def apply_decision_thresholds(probabilities: np.ndarray, thresholds: dict) -> np.ndarray:
    """
    Pondère les probabilités prédites par un multiplicateur par classe avant
    argmax (PAS un simple argmax) : une classe absente de `thresholds` garde
    un multiplicateur de 1.0 (pas d'ajustement).

    Seule implémentation de cette règle dans tout le projet : réutilisée par
    `SOCModel.predict` (inférence), `ModelTrainer.tune_decision_thresholds`
    (grid search des seuils) et `ModelTrainer.initiate_model_trainer`
    (évaluation train/test avec les seuils retenus), pour que les trois ne
    puissent jamais diverger.
    """
    try:
        n_classes = probabilities.shape[1]
        multipliers = np.array([thresholds.get(c, 1.0) for c in range(n_classes)])
        return np.argmax(probabilities * multipliers, axis=1)

    except Exception as e:
        raise SocException(e, sys) from e


class SOCModel:
    """
    Encapsule les trois artefacts nécessaires pour prédire sur une alerte SOC
    brute : l'objet de préprocessing fitté (`preprocessing.pkl`, produit par
    `DataTransformation`), le modèle entraîné (`ModelTrainer`), et les seuils
    de décision ajustés post-hoc (`ModelTrainer.tune_decision_thresholds`).

    Sauvegardé tel quel (via `save_object`) comme unique artefact de
    production : `model_pusher` n'a qu'un seul fichier à déployer.
    """

    def __init__(self, preprocessing_object: dict, trained_model_object, decision_thresholds: dict):
        """
        :param preprocessing_object:
            dict produit par DataTransformation.initiate_data_transformation
            (ColumnTransformer + cartes de target encoding + vocabulaire MITRE
            + DetectorId rares/connus + feature_columns_order...).
        :param trained_model_object:
            estimateur sklearn-compatible entraîné (predict_proba requis),
            construit par ModelTrainer.build_model.
        :param decision_thresholds:
            dict {classe_encodée: multiplicateur}, appliqué à la probabilité
            prédite de chaque classe avant argmax (cf. predict). Les clés
            attendues sont celles de TargetValueMapping (0=BenignPositive,
            1=FalsePositive, 2=TruePositive) ; une classe absente du dict
            garde un multiplicateur de 1.0 (pas d'ajustement).
        """
        try:
            self.preprocessing_object = preprocessing_object
            self.trained_model_object = trained_model_object
            self.decision_thresholds = decision_thresholds

        except Exception as e:
            raise SocException(e, sys) from e

    def _apply_preprocessing(self, dataframe: DataFrame) -> np.ndarray:
        """
        Method Name :
            _apply_preprocessing

        Description :
            Transforme un DataFrame d'alertes brutes (même schéma que la
            sortie de `DataTransformation.build_alert_level`, AVANT feature
            engineering) en la matrice de features numérique attendue par
            `trained_model_object`, en appliquant EXACTEMENT les mêmes
            statistiques apprises sur le train (target encoding, vocabulaire
            MITRE, DetectorId rares/connus, ColumnTransformer fitté...) que
            pendant `initiate_data_transformation`.

            Cette logique n'est PAS dupliquée ici : elle vit dans
            SOC.utils.feature_pipeline (fonctions apply-only, sans fit),
            importée à la fois par DataTransformation (pour transformer le
            test) et par SOCModel (pour transformer à l'inférence). Voir le
            docstring de `feature_pipeline.apply_full_preprocessing` pour le
            détail des étapes.

        Output :
            np.ndarray (float32), une ligne par alerte.
        """
        try:
            return apply_full_preprocessing(dataframe, self.preprocessing_object)

        except Exception as e:
            raise SocException(e, sys) from e

    def predict(self, dataframe: DataFrame) -> np.ndarray:
        """
        Method Name :
            predict

        Description :
            Prédit la classe de chaque alerte, PAS par simple argmax des
            probabilités mais en les pondérant d'abord par
            `decision_thresholds` (ajustés sur la validation pour protéger
            recall(FalsePositive) et recall(BenignPositive) sans sacrifier
            recall(TruePositive), cf. ModelTrainer.tune_decision_thresholds).

        Output :
            np.ndarray d'entiers (classes encodées, cf. TargetValueMapping).
        """
        try:
            logging.info("Entered predict method of SOCModel class")

            X = self._apply_preprocessing(dataframe)
            probabilities = self.trained_model_object.predict_proba(X)
            predictions = apply_decision_thresholds(probabilities, self.decision_thresholds)

            logging.info("Exited predict method of SOCModel class")

            return predictions

        except Exception as e:
            raise SocException(e, sys) from e

    def __repr__(self):
        return f"SOCModel(trained_model_object={type(self.trained_model_object).__name__})"

    def __str__(self):
        return f"SOCModel(trained_model_object={type(self.trained_model_object).__name__})"
