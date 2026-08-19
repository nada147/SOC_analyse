import gc
import sys

import numpy as np
import pandas as pd
from pandas import DataFrame, Series
from scipy.stats import chi2_contingency, kurtosis, skew
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from SOC.entity.config_entity import DataTransformationConfig
from SOC.entity.artifact_entity import (
    DataTransformationArtifact,
    DataValidationArtifact,
)
from SOC.entity.estimator import TargetValueMapping
from SOC.exception import SocException
from SOC.logger import logging
from SOC.constants import (
    ALERT_KEY_COLUMNS,
    TARGET_COLUMN,
    DATA_TRANSFORMATION_MIN_DETECTOR_COUNT,
    DATA_TRANSFORMATION_SKEW_THRESHOLD,
    DATA_TRANSFORMATION_TE_N_SPLITS,
    DATA_TRANSFORMATION_TE_SMOOTHING,
    DATA_TRANSFORMATION_TOP_MITRE_TECHNIQUES,
    DATA_TRANSFORMATION_MIN_MITRE_TECHNIQUE_COUNT,
    DATA_TRANSFORMATION_MI_SAMPLE_SIZE,
    DATA_TRANSFORMATION_MI_LOW_THRESHOLD,
)
from SOC.utils.main_utils import (
    save_numpy_array_data,
    save_object,
    write_yaml_file,
)
from SOC.utils.feature_pipeline import (
    SPARSE_FLAG_COLUMNS,
    LOW_VALUE_COLUMNS,
    ONEHOT_CATEGORICAL_COLUMNS,
    TARGET_ENCODED_COLUMNS,
    engineer_features,
    split_mitre_techniques,
    multi_hot_encode,
    rare_mitre_flag,
    apply_mitre_technique_flags,
    drop_low_value_columns,
    bucket_detector_ids_fit,
    bucket_detector_ids_apply,
    apply_target_encoding,
)


class DataTransformation:
    """
    Transforme les fichiers GUIDE bruts (niveau `evidence`, une ligne par
    preuve technique) validés par DataValidation en une matrice de features
    numérique au niveau `alerte` (une ligne par alerte SOC), prête pour
    l'entraînement d'un modèle de classification.

    Étapes :
        1. Agrégation evidence -> alerte (clé OrgId/IncidentId/AlertId)
        2. Feature engineering (temporel, ratios, comptages d'entités)
        3. Multi-hot des techniques MITRE ATT&CK, sélectionnées par association
           avec la cible (V de Cramér, train uniquement) plutôt que par fréquence
        4. Élagage des colonnes à très faible pouvoir prédictif (EDA)
        5. Bucketing des DetectorId rares (appris sur le train uniquement)
        6. Target encoding multiclasse lissé, K-fold (sans fuite)
        7. Encodage catégoriel (one-hot) + normalisation (log1p + standardisation)
        8. Diagnostic d'information mutuelle sur les features finales (mesure &
           rapport, pas d'élagage automatique)
        9. Sauvegarde des arrays transformés, de l'objet de préprocessing et
           d'un rapport complet (skewness/kurtosis, association MITRE, MI...)
    """

    def __init__(
        self,
        data_validation_artifact: DataValidationArtifact,
        data_transformation_config: DataTransformationConfig,
    ):
        """
        :param data_validation_artifact:
            output reference of data validation artifact stage
        :param data_transformation_config:
            configuration for data transformation
        """
        try:
            self.data_validation_artifact = data_validation_artifact
            self.data_transformation_config = data_transformation_config

        except Exception as e:
            raise SocException(e, sys) from e

    # ------------------------------------------------------------------
    # 1. Agrégation evidence -> alerte
    # ------------------------------------------------------------------

    @staticmethod
    def build_alert_level(file_path: str) -> DataFrame:
        """
        Method Name :
            build_alert_level

        Description :
            Agrège un fichier GUIDE brut (niveau `evidence`) en un dataset
            au niveau ALERTE (clé OrgId/IncidentId/AlertId). Lu par passes
            étroites (peu de colonnes à la fois) pour limiter l'empreinte
            mémoire sur un fichier pouvant compter plusieurs millions de
            lignes brutes.

            @staticmethod : ne dépend d'aucun état d'instance -> réutilisable
            directement (`DataTransformation.build_alert_level(path)`) par
            ModelEvaluation pour reconstruire les alertes de test brutes, sans
            avoir à instancier un DataTransformation complet pour ça.

        Output :
            DataFrame au niveau alerte, une ligne par (OrgId, IncidentId, AlertId).
        """
        try:
            key = ALERT_KEY_COLUMNS

            logging.info(f"Building alert-level dataset from {file_path}")

            # --- A : identité de l'alerte ---
            df = pd.read_parquet(
                file_path, columns=key + ["IncidentGrade", "Category", "DetectorId", "AlertTitle"]
            )
            a_part = df.groupby(key, sort=False).agg(
                IncidentGrade=("IncidentGrade", "first"),
                Category=("Category", "first"),
                DetectorId=("DetectorId", "first"),
                AlertTitle=("AlertTitle", "first"),
            )
            del df
            gc.collect()

            # --- B : timestamp ---
            df = pd.read_parquet(file_path, columns=key + ["Timestamp"])
            b_part = df.groupby(key, sort=False)["Timestamp"].first().to_frame()
            del df
            gc.collect()

            # --- C : MITRE / Action ---
            df = pd.read_parquet(
                file_path, columns=key + ["MitreTechniques", "ActionGrouped", "ActionGranular"]
            )
            c_part = df.groupby(key, sort=False).agg(
                MitreTechniques=("MitreTechniques", "first"),
                ActionGrouped=("ActionGrouped", "first"),
                ActionGranular=("ActionGranular", "first"),
            )
            del df
            gc.collect()

            # --- D : ThreatFamily / ResourceType / Roles / Antispam / Suspicion / Verdict ---
            df = pd.read_parquet(
                file_path,
                columns=key + [
                    "ThreatFamily", "ResourceType", "Roles",
                    "AntispamDirection", "SuspicionLevel", "LastVerdict",
                ],
            )
            df["is_malicious_verdict"] = (df["LastVerdict"] == "Malicious").astype("int8")
            df["is_incriminated"] = (df["SuspicionLevel"] == "Incriminated").astype("int8")
            d_part = df.groupby(key, sort=False).agg(
                ThreatFamily=("ThreatFamily", "first"),
                ResourceType=("ResourceType", "first"),
                Roles=("Roles", "first"),
                AntispamDirection=("AntispamDirection", "first"),
                is_malicious_verdict=("is_malicious_verdict", "max"),
                is_incriminated=("is_incriminated", "max"),
            )
            del df
            gc.collect()

            # --- E : EntityType (taille, diversité, comptage par type) ---
            df = pd.read_parquet(file_path, columns=key + ["EntityType"])
            sizes = df.groupby(key, sort=False)["EntityType"].agg(
                n_rows="size", n_distinct_entitytype="nunique"
            )
            counts = df.groupby(key + ["EntityType"], sort=False).size().unstack(fill_value=0)
            counts.columns = [f"cnt_entity_{c}" for c in counts.columns]
            e_part = sizes.join(counts)
            del df, sizes, counts
            gc.collect()

            # --- F : EvidenceRole (entité impactée) ---
            df = pd.read_parquet(file_path, columns=key + ["EvidenceRole"])
            df["is_impacted"] = (df["EvidenceRole"] == "Impacted").astype("int8")
            f_part = df.groupby(key, sort=False)["is_impacted"].sum().to_frame("n_impacted")
            del df
            gc.collect()

            # --- G : CountryCode / OSFamily (diversité géographique / OS) ---
            df = pd.read_parquet(file_path, columns=key + ["CountryCode", "OSFamily"])
            g_part = df.groupby(key, sort=False).agg(
                CountryCode=("CountryCode", "first"),
                n_distinct_country=("CountryCode", "nunique"),
                OSFamily=("OSFamily", "first"),
                n_distinct_os=("OSFamily", "nunique"),
            )
            del df
            gc.collect()

            # --- H : diversité des entités hashées (comptes, devices, IP, fichiers) ---
            df = pd.read_parquet(
                file_path,
                columns=key + ["AccountUpn", "DeviceId", "IpAddress", "Sha256", "EmailClusterId"],
            )
            h_part = df.groupby(key, sort=False).agg(
                n_distinct_account=("AccountUpn", "nunique"),
                n_distinct_device=("DeviceId", "nunique"),
                n_distinct_ip=("IpAddress", "nunique"),
                n_distinct_sha256=("Sha256", "nunique"),
                n_distinct_emailcluster=("EmailClusterId", "nunique"),
            )
            del df
            gc.collect()

            # --- I : compte principal de l'alerte (rôle Impacted en priorité) ---
            df = pd.read_parquet(file_path, columns=key + ["AccountUpn", "EvidenceRole"])
            df = df[df["AccountUpn"].notna() & (df["AccountUpn"] != -1)]
            df["role_priority"] = (df["EvidenceRole"] == "Impacted").astype(int)
            df = df.sort_values("role_priority", ascending=False).drop_duplicates(
                subset=key, keep="first"
            )
            i_part = df.set_index(key)[["AccountUpn"]].rename(columns={"AccountUpn": "main_account"})
            del df
            gc.collect()

            alerts = a_part
            for part in [b_part, c_part, d_part, e_part, f_part, g_part, h_part, i_part]:
                alerts = alerts.join(part)
            alerts = alerts.reset_index()

            n_before = len(alerts)
            alerts = alerts[alerts["IncidentGrade"].notna()].reset_index(drop=True)
            n_dropped = n_before - len(alerts)
            if n_dropped:
                logging.info(f"Dropped {n_dropped} alerts without IncidentGrade label")

            logging.info(f"Alert-level shape for {file_path}: {alerts.shape}")

            return alerts

        except Exception as e:
            raise SocException(e, sys) from e

    # ------------------------------------------------------------------
    # 2. Feature engineering
    # ------------------------------------------------------------------

    def engineer_features(self, df: DataFrame) -> DataFrame:
        """
        Ajoute les features dérivées au dataset alerte : temporel, détail
        MITRE, flags de présence pour les colonnes creuses, ratios normalisés.

        Délègue à SOC.utils.feature_pipeline.engineer_features (déterministe,
        sans statistique apprise sur le train) : garantit que le fit (ici) et
        l'inférence (SOCModel.predict) calculent EXACTEMENT les mêmes features.
        """
        try:
            return engineer_features(df, SPARSE_FLAG_COLUMNS)

        except Exception as e:
            raise SocException(e, sys) from e

    def align_entity_columns(self, train_df: DataFrame, test_df: DataFrame) -> tuple:
        """
        Les colonnes `cnt_entity_*` sont générées dynamiquement à partir des
        valeurs d'EntityType présentes dans chaque fichier. Train et test
        peuvent donc ne pas produire exactement le même ensemble de colonnes.
        On aligne le test sur le schéma appris sur le train : les colonnes
        vues uniquement en test sont retirées (jamais vues à l'entraînement),
        celles vues uniquement en train sont ajoutées à 0 en test.
        """
        try:
            train_entity_cols = {c for c in train_df.columns if c.startswith("cnt_entity_")}
            test_entity_cols = {c for c in test_df.columns if c.startswith("cnt_entity_")}

            test_only = test_entity_cols - train_entity_cols
            if test_only:
                logging.warning(
                    f"Entity types seen only in test, dropped (unseen at train time): {sorted(test_only)}"
                )
                test_df = test_df.drop(columns=list(test_only))

            train_only = train_entity_cols - test_entity_cols
            for c in train_only:
                test_df[c] = 0

            return train_df, test_df

        except Exception as e:
            raise SocException(e, sys) from e

    @staticmethod
    def cramers_v(x: Series, y: Series) -> float:
        """
        V de Cramér entre une variable binaire (x) et la cible multiclasse
        (y) : mesure d'association bornée dans [0, 1], même méthodologie
        que l'EDA (notebook 1_EDA.ipynb). Utilisé pour classer les
        techniques MITRE par pouvoir discriminant plutôt que par fréquence.
        """
        try:
            ct = pd.crosstab(x, y)
            if ct.shape[0] < 2 or ct.shape[1] < 2:
                return 0.0
            chi2 = chi2_contingency(ct)[0]
            n = ct.sum().sum()
            r, k = ct.shape
            phi2 = chi2 / n
            phi2corr = max(0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
            rcorr = r - ((r - 1) ** 2) / (n - 1)
            kcorr = k - ((k - 1) ** 2) / (n - 1)
            return float(np.sqrt(phi2corr / max(min(kcorr - 1, rcorr - 1), 1e-10)))

        except Exception as e:
            raise SocException(e, sys) from e

    def add_mitre_technique_flags(
        self, train_df: DataFrame, test_df: DataFrame, y_train: Series
    ) -> tuple:
        """
        Method Name :
            add_mitre_technique_flags

        Description :
            `MitreTechniques` est une colonne multi-valuée (plusieurs
            techniques par alerte, séparées par ';') : jusqu'ici réduite à
            un simple compte (`nb_mitre`), elle perd l'identité des
            techniques alors que 432 valeurs distinctes existent. Un
            one-hot classique ne s'applique pas à une colonne multi-valuée
            -> on construit un multi-hot vectorisé.

            Les techniques retenues ne sont PAS les plus fréquentes, mais
            celles les plus ASSOCIÉES à la cible (V de Cramér, calculé sur
            le train uniquement). La fréquence seule est un mauvais critère
            ici : une technique très fréquente (ex. T1078, comptes valides)
            peut apparaître aussi bien dans du Benign que du FP ou du TP et
            n'aide donc pas à trancher, alors qu'une technique plus rare
            mais quasi systématiquement liée à un grade serait plus utile.
            Un plancher de fréquence (DATA_TRANSFORMATION_MIN_MITRE_TECHNIQUE_COUNT)
            limite néanmoins les candidats aux techniques assez représentées
            pour donner un score stable. Le reste est regroupé dans un flag
            unique "rare" (même principe que le bucketing de DetectorId,
            adapté au cas multi-label).

        Output :
            train_df, test_df (avec les colonnes mitre_<technique> et
            has_rare_mitre_technique ajoutées), top_techniques (liste des
            techniques retenues, à conserver pour l'inférence),
            mitre_flag_cols (noms des colonnes ajoutées), coverage (part
            des occurrences couvertes par les techniques retenues),
            association_scores (V de Cramér de tous les candidats évalués,
            pour audit dans le rapport).
        """
        try:
            train_lists = split_mitre_techniques(train_df["MitreTechniques"])

            # 1. Candidats : assez d'occurrences dans le train pour un score stable
            frequency = train_lists.explode().dropna().value_counts()
            candidates = frequency[
                frequency >= DATA_TRANSFORMATION_MIN_MITRE_TECHNIQUE_COUNT
            ].index.tolist()

            if not candidates:
                logging.warning(
                    "No MITRE technique meets the minimum frequency floor "
                    f"({DATA_TRANSFORMATION_MIN_MITRE_TECHNIQUE_COUNT}), skipping technique encoding"
                )
                train_df = apply_mitre_technique_flags(train_df, [])
                test_df = apply_mitre_technique_flags(test_df, [])
                return train_df, test_df, [], ["has_rare_mitre_technique"], 0.0, {}

            # 2. Matrice de présence vectorisée pour les candidats (une seule passe)
            candidate_dummies = multi_hot_encode(train_lists, candidates)

            # 3. Score de chaque candidat par association avec la cible
            association_scores = {
                technique: self.cramers_v(candidate_dummies[technique], y_train)
                for technique in candidates
            }
            ranked = sorted(association_scores.items(), key=lambda kv: kv[1], reverse=True)
            top_techniques = [t for t, _ in ranked[:DATA_TRANSFORMATION_TOP_MITRE_TECHNIQUES]]

            coverage = float(frequency.loc[top_techniques].sum() / max(frequency.sum(), 1))

            logging.info(
                f"Top {len(top_techniques)} MITRE techniques retained by target association "
                f"(Cramér's V) out of {len(candidates)} candidates with >= "
                f"{DATA_TRANSFORMATION_MIN_MITRE_TECHNIQUE_COUNT} train occurrences "
                f"({frequency.shape[0]} distinct techniques overall). "
                f"Occurrence coverage of the selected set: {coverage:.1%}"
            )

            # 4. Application du vocabulaire retenu. Train réutilise directement
            #    candidate_dummies (déjà calculé ci-dessus, top_techniques est un
            #    sous-ensemble de candidates) au lieu de refaire un passage
            #    explode+multi-hot complet ; seul test nécessite un nouveau
            #    passage (cf. SOC.utils.feature_pipeline.apply_mitre_technique_flags),
            #    identique à celui utilisé à l'inférence.
            mitre_dummy_cols = [f"mitre_{t.replace('.', '_')}" for t in top_techniques]
            train_dummies = candidate_dummies[top_techniques].copy()
            train_dummies.columns = mitre_dummy_cols
            train_df = pd.concat([train_df, train_dummies], axis=1)
            train_df["has_rare_mitre_technique"] = rare_mitre_flag(train_lists, set(top_techniques))

            test_df = apply_mitre_technique_flags(test_df, top_techniques)

            mitre_flag_cols = mitre_dummy_cols + ["has_rare_mitre_technique"]
            association_scores_rounded = {t: round(v, 4) for t, v in association_scores.items()}

            return train_df, test_df, top_techniques, mitre_flag_cols, coverage, association_scores_rounded

        except Exception as e:
            raise SocException(e, sys) from e

    def drop_low_value_columns(self, df: DataFrame) -> DataFrame:
        """
        Retire les colonnes identifiées en EDA comme apportant une
        information mutuelle quasi nulle avec la cible.
        """
        try:
            return drop_low_value_columns(df, LOW_VALUE_COLUMNS)

        except Exception as e:
            raise SocException(e, sys) from e

    # ------------------------------------------------------------------
    # 3. Bucketing des DetectorId rares (appris sur le train uniquement)
    # ------------------------------------------------------------------

    def bucket_rare_detectors(self, train_df: DataFrame, test_df: DataFrame) -> tuple:
        """
        Regroupe les DetectorId apparaissant moins de
        DATA_TRANSFORMATION_MIN_DETECTOR_COUNT fois dans le train (ainsi que
        tout DetectorId jamais vu au train) dans un bucket unique -999.
        Statistiques calculées sur le train uniquement pour éviter toute fuite.
        """
        try:
            detector_counts_train = train_df["DetectorId"].value_counts()
            rare_detectors = detector_counts_train[
                detector_counts_train < DATA_TRANSFORMATION_MIN_DETECTOR_COUNT
            ].index
            known_detectors = set(detector_counts_train.index) - set(rare_detectors)

            # Pas de .copy() du frame entier : train_df/test_df sont des
            # références locales (pas des slices d'un autre frame), une simple
            # affectation de colonne suffit et évite de dupliquer des dizaines
            # de colonnes juste pour en ajouter une.
            train_df["DetectorId_bucketed"] = bucket_detector_ids_fit(
                train_df["DetectorId"], set(rare_detectors)
            )
            test_df["DetectorId_bucketed"] = bucket_detector_ids_apply(
                test_df["DetectorId"], known_detectors
            )

            logging.info(
                f"{len(rare_detectors)} rare detectors bucketed "
                f"(< {DATA_TRANSFORMATION_MIN_DETECTOR_COUNT} occurrences in train). "
                f"Cardinality: {train_df['DetectorId'].nunique()} -> "
                f"{train_df['DetectorId_bucketed'].nunique()}"
            )

            # known_detectors est aussi conservé (cf. preprocessing_object) pour
            # que SOCModel.predict applique EXACTEMENT le même bucketing à l'inférence.
            return train_df, test_df, set(rare_detectors), known_detectors

        except Exception as e:
            raise SocException(e, sys) from e

    # ------------------------------------------------------------------
    # 4. Target encoding multiclasse lissé (K-fold, sans fuite)
    # ------------------------------------------------------------------

    @staticmethod
    def target_encode_smooth_multiclass(
        df_train: DataFrame,
        df_others: list,
        column: str,
        y_train: Series,
        n_splits: int = DATA_TRANSFORMATION_TE_N_SPLITS,
        smoothing: float = 20.0,
        random_state: int = 42,
    ) -> tuple:
        """
        Target encoding multiclasse avec lissage bayésien, calculé en K-fold
        sur le train (chaque ligne du train est encodée avec des statistiques
        qui excluent son propre fold, pour éviter la fuite), puis appliqué
        aux autres jeux (test) via des cartes de lissage apprises sur le
        train entier.

        Retourne :
            out_train, out_others, smooth_maps, global_rates
            (smooth_maps/global_rates sont conservés pour être appliqués
            plus tard, à l'inférence, sur de nouvelles données).
        """
        try:
            out_train = pd.DataFrame(index=df_train.index)
            global_rates = y_train.value_counts(normalize=True).sort_index()
            classes = sorted(y_train.unique())

            for cls in classes:
                out_train[f"{column}_te_{cls}"] = np.nan

            # Par groupe (valeur de `column`), la moyenne par classe -- P(y=cls |
            # column=v) -- et l'effectif ne dépendent pas l'un de l'autre : les
            # calculer pour les `len(classes)` classes à la fois via un seul
            # groupby().mean() sur `y` one-hot-encodé (au lieu d'un
            # groupby().apply(lambda...) par classe, qui reparcourt les groupes
            # à chaque fois) évite de refaire le même groupby plusieurs fois --
            # significatif sur ~1,6M lignes x 5 folds x 3 colonnes.
            def class_means_and_counts(stats: DataFrame) -> tuple:
                cnt = stats.groupby(column)["y"].size()
                onehot = pd.get_dummies(stats["y"]).reindex(columns=classes, fill_value=0)
                means = onehot.groupby(stats[column].values).mean()
                return means, cnt

            kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            for tr_idx, val_idx in kf.split(df_train):
                fold_tr = df_train.iloc[tr_idx]
                fold_val = df_train.iloc[val_idx]
                y_fold_tr = y_train.iloc[tr_idx]

                stats = pd.DataFrame({column: fold_tr[column].values, "y": y_fold_tr.values})
                means, cnt = class_means_and_counts(stats)
                for cls in classes:
                    smooth = (means[cls] * cnt + global_rates[cls] * smoothing) / (cnt + smoothing)
                    out_train.loc[fold_val.index, f"{column}_te_{cls}"] = (
                        fold_val[column].map(smooth).fillna(global_rates[cls]).values
                    )

            stats_full = pd.DataFrame({column: df_train[column].values, "y": y_train.values})
            means_full, cnt_full = class_means_and_counts(stats_full)
            smooth_maps = {
                cls: (means_full[cls] * cnt_full + global_rates[cls] * smoothing) / (cnt_full + smoothing)
                for cls in classes
            }

            # Application aux autres jeux (test), identique à l'inférence
            # (cf. SOC.utils.feature_pipeline.apply_target_encoding).
            out_others = [
                apply_target_encoding(df_other, column, smooth_maps, global_rates)
                for df_other in df_others
            ]

            return out_train, out_others, smooth_maps, global_rates

        except Exception as e:
            raise SocException(e, sys) from e

    # ------------------------------------------------------------------
    # 5. Diagnostics skewness / kurtosis
    # ------------------------------------------------------------------

    @staticmethod
    def skew_kurtosis_report(df: DataFrame, columns: list) -> dict:
        try:
            report = {}
            for c in columns:
                values = df[c].dropna().astype(float)
                if values.nunique() <= 1:
                    report[c] = {"skewness": 0.0, "kurtosis": 0.0}
                    continue
                report[c] = {
                    "skewness": round(float(skew(values)), 4),
                    "kurtosis": round(float(kurtosis(values)), 4),
                }
            return report

        except Exception as e:
            raise SocException(e, sys) from e

    @staticmethod
    def compute_feature_mutual_information(
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list,
        discrete_mask: list,
        sample_size: int = DATA_TRANSFORMATION_MI_SAMPLE_SIZE,
        random_state: int = 42,
    ) -> dict:
        """
        Information mutuelle de chaque feature FINALE (post-préprocessing,
        après one-hot/log1p/target encoding) avec la cible. Calculée sur un
        échantillon pour rester rapide sur un dataset de plusieurs centaines
        de milliers d'alertes (même logique que l'EDA, notebook 1_EDA.ipynb).

        Sert de diagnostic pour valider que les colonnes ajoutées (ex.
        multi-hot MITRE, comptages d'entités) apportent réellement de
        l'information -> exposé dans le rapport de transformation, pas
        utilisé pour élaguer automatiquement (décision laissée à l'analyse
        du rapport / à model_trainer).
        """
        try:
            n = X.shape[0]
            if n > sample_size:
                rng = np.random.default_rng(random_state)
                idx = rng.choice(n, size=sample_size, replace=False)
                X_sample, y_sample = X[idx], y[idx]
            else:
                X_sample, y_sample = X, y

            mi_scores = mutual_info_classif(
                X_sample, y_sample, discrete_features=discrete_mask, random_state=random_state
            )
            ranking = sorted(zip(feature_names, mi_scores), key=lambda kv: kv[1], reverse=True)
            return {name: round(float(score), 5) for name, score in ranking}

        except Exception as e:
            raise SocException(e, sys) from e

    # ------------------------------------------------------------------
    # 6. Pipeline de transformation (encodage + normalisation)
    # ------------------------------------------------------------------

    @staticmethod
    def build_preprocessing_pipeline(
        cat_cols: list, log_cols: list, continuous_num_cols: list, binary_cols: list
    ) -> ColumnTransformer:
        """
        - cat_cols : one-hot encoding (cardinalité raisonnable, ex. Category, OSFamily)
        - log_cols : features de comptage fortement asymétriques -> log1p + standardisation
        - continuous_num_cols : ratios / colonnes target-encodées -> standardisation
        - binary_cols : flags 0/1 (verdicts, présence, techniques MITRE...) ->
          passthrough, volontairement NON standardisés. Deux raisons : (1)
          la standardisation d'un flag binaire n'apporte rien à des modèles
          à base d'arbres (invariants aux transformations monotones), (2)
          une colonne binaire standardisée (ex. valeurs -1.05 / 0.96 au lieu
          de 0 / 1) est classée "continuous" par
          sklearn.utils.multiclass.type_of_target au lieu de "binary", ce
          qui fausse le diagnostic d'information mutuelle en aval.
        """
        try:
            transformers = []

            if cat_cols:
                transformers.append(
                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
                )

            if log_cols:
                transformers.append(
                    (
                        "log_num",
                        Pipeline(steps=[
                            (
                                "log1p",
                                FunctionTransformer(
                                    np.log1p, validate=True, feature_names_out="one-to-one"
                                ),
                            ),
                            ("scale", StandardScaler()),
                        ]),
                        log_cols,
                    )
                )

            if continuous_num_cols:
                transformers.append(("num", StandardScaler(), continuous_num_cols))

            if binary_cols:
                transformers.append(("binary", "passthrough", binary_cols))

            return ColumnTransformer(transformers=transformers, remainder="drop")

        except Exception as e:
            raise SocException(e, sys) from e

    # ------------------------------------------------------------------
    # 7. Orchestration
    # ------------------------------------------------------------------

    def initiate_data_transformation(self) -> DataTransformationArtifact:
        """
        Method Name :
            initiate_data_transformation

        Description :
            Construit le dataset au niveau alerte pour le train et le test,
            applique le feature engineering, le bucketing/target encoding
            (appris sur le train uniquement) et le pipeline de normalisation,
            puis sauvegarde les arrays numpy transformés, l'objet de
            préprocessing (réutilisable à l'inférence) et un rapport de
            transformation.

        Output :
            DataTransformationArtifact

        On Failure :
            Write an exception log and raise an exception.
        """
        logging.info("Entered initiate_data_transformation method of DataTransformation class")

        try:
            if not self.data_validation_artifact.validation_status:
                raise Exception(
                    f"Data validation failed, cannot transform data: "
                    f"{self.data_validation_artifact.message}"
                )

            # --- 1. Agrégation evidence -> alerte ---
            train_df = self.build_alert_level(self.data_validation_artifact.valid_train_file_path)
            test_df = self.build_alert_level(self.data_validation_artifact.valid_test_file_path)

            # --- 2. Feature engineering ---
            train_df = self.engineer_features(train_df)
            test_df = self.engineer_features(test_df)

            train_df, test_df = self.align_entity_columns(train_df, test_df)

            # --- 3. Encodage de la cible (fait tôt : nécessaire pour classer
            #        les techniques MITRE par association avec la cible ci-dessous) ---
            target_mapping = TargetValueMapping()._asdict()
            train_df[f"{TARGET_COLUMN}_encoded"] = train_df[TARGET_COLUMN].map(target_mapping)
            test_df[f"{TARGET_COLUMN}_encoded"] = test_df[TARGET_COLUMN].map(target_mapping)

            for name, df in [("train", train_df), ("test", test_df)]:
                n_unmapped = df[f"{TARGET_COLUMN}_encoded"].isna().sum()
                if n_unmapped:
                    logging.warning(f"{n_unmapped} alerts in {name} have an unmapped target label, dropped")
            train_df = train_df[train_df[f"{TARGET_COLUMN}_encoded"].notna()].reset_index(drop=True)
            test_df = test_df[test_df[f"{TARGET_COLUMN}_encoded"].notna()].reset_index(drop=True)

            y_train = train_df[f"{TARGET_COLUMN}_encoded"].astype(int)
            y_test = test_df[f"{TARGET_COLUMN}_encoded"].astype(int)

            # --- 4. Multi-hot des techniques MITRE ATT&CK, sélectionnées par
            #        association avec la cible (V de Cramér, train uniquement) ---
            (
                train_df, test_df, top_mitre_techniques, mitre_flag_cols,
                mitre_coverage, mitre_association_scores,
            ) = self.add_mitre_technique_flags(train_df, test_df, y_train)

            # --- 5. Élagage des colonnes à faible valeur ---
            train_df = self.drop_low_value_columns(train_df)
            test_df = self.drop_low_value_columns(test_df)

            # --- 6. Bucketing DetectorId (fit sur train uniquement) ---
            train_df, test_df, rare_detectors, known_detectors = self.bucket_rare_detectors(train_df, test_df)

            # --- 7. Sélection des features de comptage (candidates au log1p) ---
            count_like_cols = ["n_rows", "n_distinct_entitytype"]
            count_like_cols += sorted(c for c in train_df.columns if c.startswith("cnt_entity_"))
            count_like_cols += [
                "n_impacted", "n_distinct_country", "n_distinct_os", "n_distinct_account",
                "n_distinct_device", "n_distinct_ip", "n_distinct_sha256",
                "n_distinct_emailcluster", "nb_mitre",
            ]
            count_like_cols = [c for c in count_like_cols if c in train_df.columns]

            skew_kurt_before = self.skew_kurtosis_report(train_df, count_like_cols)
            log_cols = [
                c for c in count_like_cols
                if abs(skew_kurt_before[c]["skewness"]) > DATA_TRANSFORMATION_SKEW_THRESHOLD
            ]
            other_count_cols = [c for c in count_like_cols if c not in log_cols]

            logging.info(
                f"{len(log_cols)}/{len(count_like_cols)} count features log1p-transformed "
                f"(|skewness| > {DATA_TRANSFORMATION_SKEW_THRESHOLD}): {log_cols}"
            )

            # Flags 0/1 : gardés à part, non standardisés (cf. build_preprocessing_pipeline)
            binary_like_cols = (
                {"is_malicious_verdict", "is_incriminated", "has_mitre", "is_weekend"}
                | {f"has_{c}" for c in SPARSE_FLAG_COLUMNS}
                | set(mitre_flag_cols)
            )

            ratio_flag_cols = (
                ["pct_impacted", "is_malicious_verdict", "is_incriminated", "has_mitre",
                 "hour", "dow", "is_weekend"]
                + [f"has_{c}" for c in SPARSE_FLAG_COLUMNS]
                + mitre_flag_cols
            )
            ratio_flag_cols = [c for c in ratio_flag_cols if c in train_df.columns]

            # --- 8. Target encoding (fit sur train uniquement, appliqué au test) ---
            train_df["main_account"] = train_df["main_account"].fillna(-1)
            test_df["main_account"] = test_df["main_account"].fillna(-1)

            te_train_parts, te_test_parts = [], []
            te_state = {}
            for col in TARGET_ENCODED_COLUMNS:
                smoothing = DATA_TRANSFORMATION_TE_SMOOTHING.get(col, 20.0)
                logging.info(
                    f"K-fold target encoding '{col}' "
                    f"({train_df[col].nunique()} distinct values in train, "
                    f"{DATA_TRANSFORMATION_TE_N_SPLITS} folds)..."
                )
                te_tr, (te_te,), smooth_maps, global_rates = self.target_encode_smooth_multiclass(
                    train_df, [test_df], col, y_train, smoothing=smoothing
                )
                te_train_parts.append(te_tr)
                te_test_parts.append(te_te)
                te_state[col] = {
                    "smooth_maps": smooth_maps,
                    "global_rates": global_rates,
                    "smoothing": smoothing,
                }
                logging.info(f"K-fold target encoding '{col}' done")

            train_df = pd.concat([train_df] + te_train_parts, axis=1)
            test_df = pd.concat([test_df] + te_test_parts, axis=1)
            te_cols = [c for part in te_train_parts for c in part.columns]

            # --- 9. Assemblage du jeu de features final ---
            cat_cols = [c for c in ONEHOT_CATEGORICAL_COLUMNS if c in train_df.columns]
            log_cols = [c for c in log_cols if c in train_df.columns]
            other_num_cols = [c for c in (other_count_cols + ratio_flag_cols + te_cols) if c in train_df.columns]
            binary_cols = [c for c in other_num_cols if c in binary_like_cols]
            continuous_num_cols = [c for c in other_num_cols if c not in binary_like_cols]

            for c in cat_cols:
                train_df[c] = train_df[c].fillna("missing").astype(str)
                test_df[c] = test_df[c].fillna("missing").astype(str)

            preprocessor = self.build_preprocessing_pipeline(
                cat_cols, log_cols, continuous_num_cols, binary_cols
            )

            feature_columns_order = cat_cols + log_cols + continuous_num_cols + binary_cols
            logging.info(
                f"Fitting preprocessing pipeline on {len(feature_columns_order)} raw columns "
                f"({len(cat_cols)} one-hot, {len(log_cols)} log1p+scale, "
                f"{len(continuous_num_cols)} scaled, {len(binary_cols)} binary passthrough)..."
            )
            X_train = preprocessor.fit_transform(train_df[feature_columns_order])
            X_test = preprocessor.transform(test_df[feature_columns_order])
            logging.info(f"Preprocessing pipeline fitted. Final feature matrix: {X_train.shape}")

            skew_kurt_after = self.skew_kurtosis_report(train_df, log_cols)

            # --- 10. Diagnostic : information mutuelle des features FINALES avec la
            #         cible (post one-hot/log1p/target-encoding), pour repérer les
            #         colonnes qui n'apportent quasiment rien plutôt que de les garder
            #         par défaut. Mesure & rapport uniquement, pas d'élagage automatique.
            #         cat__/binary__ sont des colonnes 0/1 non standardisées ->
            #         correctement reconnues "discrete" par sklearn (cf.
            #         build_preprocessing_pipeline pour le pourquoi du passthrough). ---
            output_feature_names = list(preprocessor.get_feature_names_out())
            discrete_mask = [
                name.startswith("cat__") or name.startswith("binary__")
                for name in output_feature_names
            ]

            mi_sample_size = min(DATA_TRANSFORMATION_MI_SAMPLE_SIZE, X_train.shape[0])
            logging.info(
                f"Computing mutual information for {len(output_feature_names)} final features "
                f"on a sample of {mi_sample_size:,} alerts (this is typically the slowest step, "
                f"k-nearest-neighbors based for continuous features)..."
            )
            mi_ranking = self.compute_feature_mutual_information(
                np.asarray(X_train, dtype=np.float64), y_train.values,
                output_feature_names, discrete_mask,
            )
            logging.info("Mutual information diagnostic done")
            low_mi_features = [
                f for f, score in mi_ranking.items() if score < DATA_TRANSFORMATION_MI_LOW_THRESHOLD
            ]
            if low_mi_features:
                logging.warning(
                    f"{len(low_mi_features)} final features have near-zero mutual information "
                    f"with the target (< {DATA_TRANSFORMATION_MI_LOW_THRESHOLD}), candidates for "
                    f"pruning in a future iteration: {low_mi_features}"
                )

            # --- 11. Sauvegarde des arrays transformés ---
            # float32 (pas float64) : le train complet fait ~1,6M lignes après
            # transformation, et model_trainer charge train + validation split +
            # (potentiellement) plusieurs modèles en mémoire simultanément sur une
            # machine à 16 Go de RAM. float64 doublerait inutilement l'empreinte.
            # Assemblage par pré-allocation + affectation de colonnes plutôt que
            # np.c_[...] : np.c_ concatène deux tableaux déjà castés en float32,
            # ce qui ajoute une 3e copie complète du tableau (features + cast +
            # concat) au moment où l'array est le plus volumineux du pipeline.
            def to_float32_array(X, y: Series) -> np.ndarray:
                arr = np.empty((X.shape[0], X.shape[1] + 1), dtype=np.float32)
                arr[:, :-1] = X
                arr[:, -1] = y.values
                return arr

            train_arr = to_float32_array(X_train, y_train)
            test_arr = to_float32_array(X_test, y_test)

            logging.info(
                f"Saving transformed arrays (float32): train {train_arr.shape}, test {test_arr.shape}..."
            )
            save_numpy_array_data(self.data_transformation_config.transformed_train_file_path, train_arr)
            save_numpy_array_data(self.data_transformation_config.transformed_test_file_path, test_arr)

            # --- 12. Sauvegarde de l'objet de préprocessing (réutilisable à l'inférence) ---
            preprocessing_object = {
                "column_transformer": preprocessor,
                "cat_cols": cat_cols,
                "log_cols": log_cols,
                "continuous_num_cols": continuous_num_cols,
                "binary_cols": binary_cols,
                "feature_columns_order": feature_columns_order,
                "min_detector_count": DATA_TRANSFORMATION_MIN_DETECTOR_COUNT,
                "rare_detectors": rare_detectors,
                "known_detectors": known_detectors,
                "target_encoding": te_state,
                "target_encoded_columns": TARGET_ENCODED_COLUMNS,
                "sparse_flag_columns": SPARSE_FLAG_COLUMNS,
                "top_mitre_techniques": top_mitre_techniques,
                "mitre_flag_columns": mitre_flag_cols,
                "dropped_low_value_columns": LOW_VALUE_COLUMNS,
                "target_column": TARGET_COLUMN,
                "target_mapping": target_mapping,
            }
            save_object(self.data_transformation_config.transformed_object_file_path, preprocessing_object)

            # --- 13. Rapport de transformation ---
            report = {
                "n_alerts_train": int(len(train_df)),
                "n_alerts_test": int(len(test_df)),
                "target_distribution_train": {
                    k: int(v) for k, v in train_df[TARGET_COLUMN].value_counts().items()
                },
                "target_distribution_test": {
                    k: int(v) for k, v in test_df[TARGET_COLUMN].value_counts().items()
                },
                "target_mapping": target_mapping,
                "dropped_low_value_columns": LOW_VALUE_COLUMNS,
                "rare_detectors_count": int(len(rare_detectors)),
                "detector_cardinality_train_raw": int(train_df["DetectorId"].nunique()),
                "detector_cardinality_train_bucketed": int(train_df["DetectorId_bucketed"].nunique()),
                "top_mitre_techniques": top_mitre_techniques,
                "mitre_technique_coverage": round(mitre_coverage, 4),
                "mitre_flag_columns": mitre_flag_cols,
                "mitre_technique_association_scores": mitre_association_scores,
                "onehot_categorical_columns": cat_cols,
                "target_encoded_source_columns": TARGET_ENCODED_COLUMNS,
                "target_encoded_output_columns": te_cols,
                "log1p_transformed_columns": log_cols,
                "skewness_kurtosis_before_log1p": skew_kurt_before,
                "skewness_kurtosis_after_log1p": skew_kurt_after,
                "feature_mutual_information": mi_ranking,
                "low_mutual_information_features": low_mi_features,
                "mutual_information_sample_size": int(min(DATA_TRANSFORMATION_MI_SAMPLE_SIZE, len(train_df))),
                "final_feature_columns": feature_columns_order,
                "final_feature_matrix_shape_train": list(X_train.shape),
                "final_feature_matrix_shape_test": list(X_test.shape),
            }
            write_yaml_file(self.data_transformation_config.transformation_report_file_path, report)

            data_transformation_artifact = DataTransformationArtifact(
                transformed_object_file_path=self.data_transformation_config.transformed_object_file_path,
                transformed_train_file_path=self.data_transformation_config.transformed_train_file_path,
                transformed_test_file_path=self.data_transformation_config.transformed_test_file_path,
                transformation_report_file_path=self.data_transformation_config.transformation_report_file_path,
            )

            logging.info(f"Data transformation artifact: {data_transformation_artifact}")
            logging.info("Exited initiate_data_transformation method of DataTransformation class")

            return data_transformation_artifact

        except Exception as e:
            raise SocException(e, sys) from e
