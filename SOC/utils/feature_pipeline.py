import sys

import numpy as np
import pandas as pd
from pandas import DataFrame, Series

from SOC.exception import SocException
from SOC.logger import logging
from SOC.utils.main_utils import drop_columns


"""
Logique de préprocessing APPLY-ONLY (pas de fit) partagée entre
`SOC.components.data_transformation.DataTransformation` (qui l'utilise à la
fois pour fitter le train et pour transformer le test) et
`SOC.entity.estimator.SOCModel` (qui l'utilise pour transformer de nouvelles
alertes à l'inférence, avec les artefacts déjà fittés issus de
`preprocessing.pkl`).

Toute statistique apprise sur le train (cartes de target encoding, techniques
MITRE retenues, DetectorId rares/connus...) reste calculée dans
`DataTransformation` -- ce module ne fait qu'appliquer ces statistiques à un
DataFrame, de façon strictement identique que ce soit pendant
`initiate_data_transformation` (train/test) ou pendant `SOCModel.predict`
(inférence).
"""

# Colonnes texte trop creuses (>99% de NaN, cf. EDA) : seule leur présence
# est informative, pas leur valeur brute -> transformées en flag binaire.
SPARSE_FLAG_COLUMNS = ["ThreatFamily", "ResourceType", "Roles", "AntispamDirection"]

# Comptages par type d'entité identifiés comme quasi non-informatifs en EDA
# (information mutuelle proche de zéro) + colonnes d'action trop creuses.
LOW_VALUE_COLUMNS = [
    "cnt_entity_Malware", "cnt_entity_GenericEntity", "cnt_entity_SecurityGroup",
    "cnt_entity_ActiveDirectoryDomain", "cnt_entity_BlobContainer", "cnt_entity_Blob",
    "cnt_entity_MailboxConfiguration", "cnt_entity_IoTDevice", "cnt_entity_AmazonResource",
    "cnt_entity_Nic", "cnt_entity_Container", "cnt_entity_GoogleCloudResource",
    "cnt_entity_KubernetesCluster", "cnt_entity_ContainerImage", "cnt_entity_KubernetesNamespace",
    "cnt_entity_KubernetesPod", "cnt_entity_ContainerRegistry",
    "ActionGrouped", "ActionGranular",
]

# Variables catégorielles à cardinalité raisonnable -> one-hot encoding direct.
ONEHOT_CATEGORICAL_COLUMNS = ["Category", "OSFamily"]

# Variables catégorielles à haute cardinalité (des milliers de valeurs) :
# un one-hot ferait exploser la dimensionnalité -> bucketing + target encoding.
TARGET_ENCODED_COLUMNS = ["DetectorId_bucketed", "CountryCode", "main_account"]


# ----------------------------------------------------------------------
# Feature engineering (déterministe, sans statistique apprise sur le train)
# ----------------------------------------------------------------------

def engineer_features(df: DataFrame, sparse_flag_columns: list = SPARSE_FLAG_COLUMNS) -> DataFrame:
    """
    Ajoute les features dérivées au dataset alerte : temporel, détail
    MITRE, flags de présence pour les colonnes creuses, ratios normalisés.

    Ne dépend d'aucune statistique apprise sur le train -> identique au fit
    (data_transformation) et à l'inférence (estimator.SOCModel).
    """
    try:
        df = df.copy()

        # --- Temporel ---
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True, errors="coerce")
        df["hour"] = df["Timestamp"].dt.hour.fillna(-1).astype("int16")
        df["dow"] = df["Timestamp"].dt.dayofweek.fillna(-1).astype("int16")
        df["is_weekend"] = (df["dow"] >= 5).astype("int8")

        # --- Détail MITRE (nombre de techniques, pas juste présence) ---
        # Vectorisé (pas de .apply ligne à ligne) : significatif sur les
        # ~1,6M lignes du train.
        mitre_raw = df["MitreTechniques"].fillna("")
        df["nb_mitre"] = np.where(mitre_raw.eq(""), 0, mitre_raw.str.count(";") + 1).astype("int16")
        df["has_mitre"] = (df["nb_mitre"] > 0).astype("int8")

        # --- Flags de présence pour les colonnes très creuses (>99% de NaN) ---
        for c in sparse_flag_columns:
            df[f"has_{c}"] = df[c].notna().astype("int8")

        # --- Ratios normalisés ---
        df["pct_impacted"] = df["n_impacted"] / df["n_rows"].replace(0, 1)

        return df

    except Exception as e:
        raise SocException(e, sys) from e


# ----------------------------------------------------------------------
# Techniques MITRE ATT&CK (multi-hot)
# ----------------------------------------------------------------------

def split_mitre_techniques(series: Series) -> Series:
    """
    Colonne `MitreTechniques` (multi-valuée, séparée par ';') -> liste de
    techniques. Le split lui-même est vectorisé (`str.split`, C/Cython côté
    pandas) ; seul le strip/filtrage des tokens vides reste ligne à ligne
    (pas de forme vectorisée sûre pour ça sans risquer un comportement différent).
    """
    try:
        split = series.fillna("").str.split(";")
        return split.apply(lambda tokens: [t.strip() for t in tokens if t.strip()])
    except Exception as e:
        raise SocException(e, sys) from e


def multi_hot_encode(lists_series: Series, techniques: list) -> DataFrame:
    """Multi-hot vectorisé d'une colonne de listes contre un vocabulaire fixe."""
    try:
        exploded = lists_series.explode()
        kept = exploded[exploded.isin(techniques)]
        dummies = pd.get_dummies(kept)
        dummies = dummies.reindex(columns=techniques, fill_value=0)
        dummies = dummies.groupby(level=0).max()
        dummies = dummies.reindex(lists_series.index, fill_value=0)
        return dummies.astype("int8")
    except Exception as e:
        raise SocException(e, sys) from e


def rare_mitre_flag(lists_series: Series, kept_set: set) -> Series:
    """Flag 1 si l'alerte référence au moins une technique hors du vocabulaire retenu."""
    try:
        exploded = lists_series.explode()
        is_rare = exploded.notna() & ~exploded.isin(kept_set)
        flag = is_rare.groupby(level=0).max()
        return flag.reindex(lists_series.index, fill_value=False).astype("int8")
    except Exception as e:
        raise SocException(e, sys) from e


def apply_mitre_technique_flags(df: DataFrame, top_mitre_techniques: list) -> DataFrame:
    """
    Applique le vocabulaire de techniques MITRE déjà retenu (`top_mitre_techniques`,
    appris sur le train par `DataTransformation.add_mitre_technique_flags`) à un
    DataFrame quelconque (test ou inférence) : ajoute les colonnes
    `mitre_<technique>` + `has_rare_mitre_technique`.
    """
    try:
        df = df.copy()
        lists_ = split_mitre_techniques(df["MitreTechniques"])

        if not top_mitre_techniques:
            df["has_rare_mitre_technique"] = (lists_.apply(len) > 0).astype("int8")
            return df

        dummies = multi_hot_encode(lists_, top_mitre_techniques)
        dummies.columns = [f"mitre_{t.replace('.', '_')}" for t in top_mitre_techniques]
        df = pd.concat([df, dummies], axis=1)
        df["has_rare_mitre_technique"] = rare_mitre_flag(lists_, set(top_mitre_techniques))

        return df

    except Exception as e:
        raise SocException(e, sys) from e


# ----------------------------------------------------------------------
# Élagage des colonnes à faible valeur
# ----------------------------------------------------------------------

def drop_low_value_columns(df: DataFrame, low_value_columns: list = LOW_VALUE_COLUMNS) -> DataFrame:
    try:
        cols_present = [c for c in low_value_columns if c in df.columns]
        return drop_columns(df, cols_present) if cols_present else df
    except Exception as e:
        raise SocException(e, sys) from e


# ----------------------------------------------------------------------
# Bucketing des DetectorId rares
# ----------------------------------------------------------------------

def bucket_detector_ids_fit(detector_ids: Series, rare_detectors: set) -> Series:
    """Variante train : tout DetectorId identifié comme rare -> -999."""
    try:
        return detector_ids.where(~detector_ids.isin(rare_detectors), -999)
    except Exception as e:
        raise SocException(e, sys) from e


def bucket_detector_ids_apply(detector_ids: Series, known_detectors: set) -> Series:
    """
    Variante test/inférence : seuls les DetectorId vus (et non rares) au
    train sont conservés tels quels ; tout le reste (rare ou jamais vu) -> -999.
    """
    try:
        return detector_ids.where(detector_ids.isin(known_detectors), -999)
    except Exception as e:
        raise SocException(e, sys) from e


# ----------------------------------------------------------------------
# Target encoding : application des cartes apprises sur le train
# ----------------------------------------------------------------------

def apply_target_encoding(df: DataFrame, column: str, smooth_maps: dict, global_rates) -> DataFrame:
    """
    Applique les cartes de target encoding lissé (`smooth_maps`, `global_rates`,
    apprises sur le train entier par `DataTransformation.target_encode_smooth_multiclass`)
    à un DataFrame quelconque (test ou inférence).
    """
    try:
        out = pd.DataFrame(index=df.index)
        for cls, smooth_map in smooth_maps.items():
            out[f"{column}_te_{cls}"] = df[column].map(smooth_map).fillna(global_rates[cls])
        return out
    except Exception as e:
        raise SocException(e, sys) from e


# ----------------------------------------------------------------------
# Assemblage final + passage dans le ColumnTransformer déjà fitté
# ----------------------------------------------------------------------

def assemble_and_transform(df: DataFrame, preprocessing_object: dict) -> np.ndarray:
    """
    Sélectionne les colonnes finales dans l'ordre appris au fit
    (`feature_columns_order`) et applique le `ColumnTransformer` déjà fitté.

    Toute colonne attendue mais absente du DataFrame (ex. un type d'entité
    `cnt_entity_*` jamais observé dans ce lot de données) est ajoutée à 0,
    même logique que `DataTransformation.align_entity_columns` pour le test.
    """
    try:
        df = df.copy()
        feature_columns_order = preprocessing_object["feature_columns_order"]

        missing_cols = [c for c in feature_columns_order if c not in df.columns]
        for c in missing_cols:
            df[c] = 0
        if missing_cols:
            logging.warning(
                f"{len(missing_cols)} colonnes attendues par le préprocesseur sont "
                f"absentes de ce lot de données, ajoutées à 0 : {missing_cols}"
            )

        for c in preprocessing_object["cat_cols"]:
            df[c] = df[c].fillna("missing").astype(str)

        column_transformer = preprocessing_object["column_transformer"]
        X = column_transformer.transform(df[feature_columns_order])

        return np.asarray(X, dtype=np.float32)

    except Exception as e:
        raise SocException(e, sys) from e


def apply_full_preprocessing(df: DataFrame, preprocessing_object: dict) -> np.ndarray:
    """
    Method Name :
        apply_full_preprocessing

    Description :
        Chaîne complète d'application (PAS de fit) du préprocessing appris
        pendant `initiate_data_transformation`, réutilisée à l'identique par
        `SOC.entity.estimator.SOCModel.predict` pour transformer de nouvelles
        alertes.

        Le `df` attendu est au niveau ALERTE (même schéma que la sortie de
        `DataTransformation.build_alert_level`, une ligne par
        OrgId/IncidentId/AlertId), AVANT feature engineering -- c'est-à-dire
        avec les colonnes brutes (Timestamp, MitreTechniques, DetectorId,
        CountryCode, OSFamily, main_account, les comptages `cnt_entity_*`,
        etc.). La cible (`IncidentGrade`) n'est pas requise pour prédire.

    Output :
        Matrice de features numpy float32, prête pour `model.predict_proba`.
    """
    try:
        df = engineer_features(df)
        df = apply_mitre_technique_flags(df, preprocessing_object["top_mitre_techniques"])
        df = drop_low_value_columns(df, preprocessing_object["dropped_low_value_columns"])

        df["DetectorId_bucketed"] = bucket_detector_ids_apply(
            df["DetectorId"], preprocessing_object["known_detectors"]
        )
        df["main_account"] = df["main_account"].fillna(-1)

        te_parts = []
        te_state = preprocessing_object["target_encoding"]
        for column in preprocessing_object["target_encoded_columns"]:
            state = te_state[column]
            te_parts.append(
                apply_target_encoding(df, column, state["smooth_maps"], state["global_rates"])
            )
        if te_parts:
            df = pd.concat([df] + te_parts, axis=1)

        return assemble_and_transform(df, preprocessing_object)

    except Exception as e:
        raise SocException(e, sys) from e
