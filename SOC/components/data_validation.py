import os
import sys

import pandas as pd
from pandas import DataFrame

from evidently import Dataset, DataDefinition, Report
from evidently.presets import DataDriftPreset

from SOC.entity.config_entity import DataValidationConfig
from SOC.entity.artifact_entity import (
    DataIngestionArtifact,
    DataValidationArtifact
)
from SOC.exception import SocException
from SOC.logger import logging
from SOC.constants import SCHEMA_FILE_PATH, DATA_VALIDATION_DRIFT_SHARE_THRESHOLD
from SOC.utils.main_utils import read_yaml_file, write_yaml_file


class DataValidation:

    def __init__(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        data_validation_config: DataValidationConfig
    ):
        """
        :param data_ingestion_artifact:
            output reference of data ingestion artifact stage
        :param data_validation_config:
            configuration for data validation
        """
        try:
            self.data_ingestion_artifact = data_ingestion_artifact
            self.data_validation_config = data_validation_config
            self._schema_config = read_yaml_file(SCHEMA_FILE_PATH)

            self._last_drifted_columns_count = 0
            self._last_drifted_columns_share = 0.0

        except Exception as e:
            raise SocException(e, sys) from e

    def validate_number_of_columns(self, dataframe: DataFrame) -> bool:
        """
        Method Name :
            validate_number_of_columns

        Description :
            Vérifie que le nombre de colonnes du dataframe correspond
            au schéma de référence défini dans config/schema.yaml.

        Output :
            True si le nombre de colonnes correspond, False sinon.
        """
        try:
            expected_columns = len(self._schema_config["columns"])
            actual_columns = len(dataframe.columns)

            logging.info(
                f"Required number of columns: {expected_columns} | "
                f"Dataframe has columns: {actual_columns}"
            )

            return actual_columns == expected_columns

        except Exception as e:
            raise SocException(e, sys) from e

    def is_column_exist(self, dataframe: DataFrame) -> bool:
        """
        Method Name :
            is_column_exist

        Description :
            Vérifie que toutes les colonnes numériques et
            catégorielles attendues (schema.yaml) sont bien
            présentes dans le dataframe.

        Output :
            True si toutes les colonnes attendues sont présentes.
        """
        try:
            dataframe_columns = list(dataframe.columns)

            missing_numerical_columns = [
                c for c in self._schema_config["numerical_columns"]
                if c not in dataframe_columns
            ]
            missing_categorical_columns = [
                c for c in self._schema_config["categorical_columns"]
                if c not in dataframe_columns
            ]

            if missing_numerical_columns:
                logging.warning(
                    f"Missing numerical columns: {missing_numerical_columns}"
                )

            if missing_categorical_columns:
                logging.warning(
                    f"Missing categorical columns: {missing_categorical_columns}"
                )

            return not (missing_numerical_columns or missing_categorical_columns)

        except Exception as e:
            raise SocException(e, sys) from e

    def detect_dataset_drift(
        self,
        base_df: DataFrame,
        current_df: DataFrame
    ) -> bool:
        """
        Compare la distribution du train et du test avec Evidently.

        Pour éviter un calcul trop lourd sur le dataset GUIDE :
        - seules les colonnes pertinentes pour le drift sont analysées ;
        - un échantillon de 100 000 lignes maximum est utilisé.
        """

        try:

            # ==========================================================
            # 1. Colonnes pertinentes pour le Data Drift
            # ==========================================================

            numerical_columns = [
                c for c in [
                    "OrgId",
                    "DetectorId",
                    "AlertTitle",
                    "DeviceId",
                    "OSFamily",
                    "OSVersion",
                    "CountryCode",
                    "State",
                    "City"
                ]
                if c in base_df.columns and c in current_df.columns
            ]

            categorical_columns = [
                c for c in [
                    "Category",
                    "MitreTechniques",
                    "ActionGrouped",
                    "ActionGranular",
                    "EntityType",
                    "EvidenceRole",
                    "ResourceType",
                    "Roles",
                    "AntispamDirection",
                    "SuspicionLevel",
                    "LastVerdict",
                    "ThreatFamily"
                ]
                if c in base_df.columns and c in current_df.columns
            ]

            logging.info(
                f"Numerical drift columns: {numerical_columns}"
            )

            logging.info(
                f"Categorical drift columns: {categorical_columns}"
            )

            # ==========================================================
            # 2. Échantillonnage
            # ==========================================================

            DRIFT_SAMPLE_SIZE = 100_000

            base_sample = base_df.sample(
                n=min(DRIFT_SAMPLE_SIZE, len(base_df)),
                random_state=42
            )

            current_sample = current_df.sample(
                n=min(DRIFT_SAMPLE_SIZE, len(current_df)),
                random_state=42
            )

            logging.info(
                f"Drift sample train: {len(base_sample):,} lignes"
            )

            logging.info(
                f"Drift sample test: {len(current_sample):,} lignes"
            )

            # ==========================================================
            # 3. Création de la définition Evidently
            # ==========================================================

            data_definition = DataDefinition(
                numerical_columns=numerical_columns,
                categorical_columns=categorical_columns
            )

            # ==========================================================
            # 4. Création des datasets Evidently
            # ==========================================================

            selected_columns = numerical_columns + categorical_columns

            reference_dataset = Dataset.from_pandas(
                base_sample[selected_columns],
                data_definition=data_definition
            )

            current_dataset = Dataset.from_pandas(
                current_sample[selected_columns],
                data_definition=data_definition
            )

            # ==========================================================
            # 5. Calcul du Data Drift
            # ==========================================================

            logging.info(
                "Starting Evidently Data Drift calculation..."
            )

            report = Report([
                DataDriftPreset()
            ])

            my_eval = report.run(
                current_dataset,
                reference_dataset
            )

            logging.info(
                "Evidently Data Drift calculation finished."
            )

            # ==========================================================
            # 6. Rapport HTML
            # ==========================================================

            html_path = (
                self.data_validation_config
                .drift_report_html_file_path
            )

            os.makedirs(
                os.path.dirname(html_path),
                exist_ok=True
            )

            my_eval.save_html(html_path)

            logging.info(
                f"Drift report (HTML) saved at: {html_path}"
            )

            # ==========================================================
            # 7. Rapport YAML
            # ==========================================================

            result_dict = my_eval.dict()
            print("\n========== EVIDENTLY RESULT ==========")
            print(result_dict.keys())
            print(result_dict)
            print("======================================\n")

            per_column = {}
            summary = {}

            for m in result_dict["metrics"]:

                # Evidently may output either 'metric_name' or 'metric_id' depending
                # on the version/format. Use whichever is present, and skip if none.
                name = m.get("metric_name") or m.get("metric_id") or m.get("id")

                if not name:
                    # Unknown metric entry format, skip safely
                    continue

                # Ensure name is a string for startswith checks
                name = str(name)

                if name.startswith("ValueDrift(column="):

                    # column may be in config or encoded in the metric id/name
                    col = m.get("config", {}).get("column")
                    if not col:
                        # try to parse from the metric id/name: ValueDrift(column=ColName)
                        import re
                        match = re.search(r"ValueDrift\(column=([^\)]+)\)", name)
                        if match:
                            col = match.group(1)

                    method = m.get("config", {}).get("method")
                    threshold = m.get("config", {}).get("threshold")
                    # value can be directly a number or nested; default to 0.0
                    try:
                        value = float(m.get("value", 0))
                    except Exception:
                        value = 0.0

                    if threshold is None:
                        # No threshold available in this Evidently output version —
                        # cannot make a reliable drift decision; mark as not drifted
                        logging.warning(
                            f"No threshold configured for ValueDrift metric for column '{col}'. "
                            "Marking as not drifted."
                        )
                        drift_detected = False
                    else:
                        is_pvalue_method = "p_value" in str(method)

                        drift_detected = (
                            value < threshold
                            if is_pvalue_method
                            else value > threshold
                        )

                    per_column[col] = {
                        "method": method,
                        "threshold": threshold,
                        "score": round(value, 4),
                        "drift_detected": bool(drift_detected)
                    }

                elif name.startswith("DriftedColumnsCount"):

                    summary["drifted_columns_count"] = int(
                        m.get("value", {}).get("count", 0)
                    )

                    summary["drifted_columns_share"] = round(
                        float(m.get("value", {}).get("share", 0.0)),
                        4
                    )

            # ==========================================================
            # 8. Sauvegarde YAML
            # ==========================================================

            yaml_path = (
                self.data_validation_config
                .drift_report_yaml_file_path
            )

            write_yaml_file(
                file_path=yaml_path,
                content={
                    "summary": summary,
                    "columns": per_column
                }
            )

            logging.info(
                f"Drift report (YAML) saved at: {yaml_path}"
            )

            # ==========================================================
            # 9. Récupération des statistiques
            # ==========================================================

            self._last_drifted_columns_count = summary.get(
                "drifted_columns_count",
                0
            )

            self._last_drifted_columns_share = summary.get(
                "drifted_columns_share",
                0.0
            )

            logging.info(
                f"Colonnes en drift : "
                f"{self._last_drifted_columns_count} "
                f"({self._last_drifted_columns_share:.1%})"
            )

            # ==========================================================
            # 10. Décision finale
            # ==========================================================

            return (
                self._last_drifted_columns_share
                <= DATA_VALIDATION_DRIFT_SHARE_THRESHOLD
            )

        except Exception as e:
            raise SocException(e, sys) from e
    def initiate_data_validation(self) -> DataValidationArtifact:
        """
        Method Name :
            initiate_data_validation

        Description :
            Initie le composant de validation des données : vérifie
            le schéma (nombre de colonnes, présence des colonnes
            attendues) puis, si le schéma est valide, la dérive
            statistique entre train et test (rapports YAML + HTML),
            et statue sur validation_status.

        Output :
            DataValidationArtifact avec le statut global et les
            chemins des fichiers validés/invalides et des rapports.

        On Failure :
            Write an exception log and raise an exception.
        """

        logging.info(
            "Entered initiate_data_validation method "
            "of DataValidation class"
        )

        try:
            validation_error_msg = ""

            train_df = pd.read_parquet(
                self.data_ingestion_artifact.train_file_path
            )
            test_df = pd.read_parquet(
                self.data_ingestion_artifact.test_file_path
            )
            # ===== DEBUG =====
            print("\n========== DEBUG DATA VALIDATION ==========")

            print("TRAIN FILE :", self.data_ingestion_artifact.train_file_path)
            print("TRAIN NB COLONNES :", len(train_df.columns))
            print("TRAIN COLONNES :", train_df.columns.tolist())

            print("\nTEST FILE :", self.data_ingestion_artifact.test_file_path)
            print("TEST NB COLONNES :", len(test_df.columns))
            print("TEST COLONNES :", test_df.columns.tolist())

            print("\nSCHEMA")
            print("NB COLONNES ATTENDUES :", len(self._schema_config["columns"]))
            print("COLONNES ATTENDUES :", self._schema_config["columns"])

            print("===========================================\n")

            # --- 1. Validation du nombre de colonnes ---
            if not self.validate_number_of_columns(train_df):
                validation_error_msg += "Nombre de colonnes incorrect dans le train. "

            if not self.validate_number_of_columns(test_df):
                validation_error_msg += "Nombre de colonnes incorrect dans le test. "

            # --- 2. Vérification de la présence des colonnes attendues ---
            if not self.is_column_exist(train_df):
                validation_error_msg += "Colonnes manquantes dans le train. "

            if not self.is_column_exist(test_df):
                validation_error_msg += "Colonnes manquantes dans le test. "

            validation_status = len(validation_error_msg) == 0

            os.makedirs(
                os.path.dirname(self.data_validation_config.valid_train_file_path),
                exist_ok=True
            )
            os.makedirs(
                os.path.dirname(self.data_validation_config.invalid_train_file_path),
                exist_ok=True
            )

            if validation_status:

                # --- 3. Détection de dérive (uniquement si schéma valide) ---
                drift_status = self.detect_dataset_drift(train_df, test_df)

                if not drift_status:
                    validation_error_msg = (
                        f"Dérive statistique trop importante entre train et test "
                        f"({self._last_drifted_columns_share:.1%} des colonnes en drift)."
                    )
                    validation_status = False

                    train_df.to_parquet(
                        self.data_validation_config.invalid_train_file_path,
                        index=False
                    )
                    test_df.to_parquet(
                        self.data_validation_config.invalid_test_file_path,
                        index=False
                    )
                else:
                    train_df.to_parquet(
                        self.data_validation_config.valid_train_file_path,
                        index=False
                    )
                    test_df.to_parquet(
                        self.data_validation_config.valid_test_file_path,
                        index=False
                    )

            else:
                train_df.to_parquet(
                    self.data_validation_config.invalid_train_file_path,
                    index=False
                )
                test_df.to_parquet(
                    self.data_validation_config.invalid_test_file_path,
                    index=False
                )

            data_validation_artifact = DataValidationArtifact(
                validation_status=validation_status,

                valid_train_file_path=
                self.data_validation_config.valid_train_file_path
                if validation_status else None,

                valid_test_file_path=
                self.data_validation_config.valid_test_file_path
                if validation_status else None,

                invalid_train_file_path=
                self.data_validation_config.invalid_train_file_path
                if not validation_status else None,

                invalid_test_file_path=
                self.data_validation_config.invalid_test_file_path
                if not validation_status else None,

                drift_report_yaml_file_path=
                self.data_validation_config.drift_report_yaml_file_path,

                drift_report_html_file_path=
                self.data_validation_config.drift_report_html_file_path,

                drifted_columns_count=self._last_drifted_columns_count,
                drifted_columns_share=self._last_drifted_columns_share,

                message=validation_error_msg
            )

            logging.info(
                f"Data validation artifact: {data_validation_artifact}"
            )

            logging.info(
                "Exited initiate_data_validation method "
                "of DataValidation class"
            )

            return data_validation_artifact

        except Exception as e:
            raise SocException(e, sys) from e