import os
import sys

import pandas as pd
from pandas import DataFrame

from SOC.entity.config_entity import DataIngestionConfig
from SOC.entity.artifact_entity import DataIngestionArtifact
from SOC.exception import SocException
from SOC.logger import logging
from SOC.data_access.postgresql_data import SOCData


class DataIngestion:

    def __init__(
        self,
        data_ingestion_config: DataIngestionConfig = DataIngestionConfig()
    ):
        """
        :param data_ingestion_config:
            configuration for data ingestion
        """
        try:
            self.data_ingestion_config = data_ingestion_config

        except Exception as e:
            raise SocException(e, sys) from e

    def export_data_into_feature_store(
        self,
        table_name: str,
        feature_store_file_path: str
    ) -> DataFrame:
        """
        Method Name :
            export_data_into_feature_store

        Description :
            Exporte une table PostgreSQL donnée vers un fichier
            Parquet du feature store. Méthode générique, réutilisée
            pour la table train et la table test.

        Output :
            Data is returned as a pandas DataFrame.

        On Failure :
            Write an exception log and raise an exception.
        """

        try:

            logging.info(
                f"Exporting table '{table_name}' from PostgreSQL"
            )

            soc_data = SOCData()

            dataframe = soc_data.export_table_as_dataframe(
                table_name=table_name
            )

            logging.info(
                f"Shape of dataframe from '{table_name}': {dataframe.shape}"
            )

            dir_path = os.path.dirname(feature_store_file_path)
            os.makedirs(dir_path, exist_ok=True)

            logging.info(
                f"Saving table '{table_name}' into feature store "
                f"file path: {feature_store_file_path}"
            )

            dataframe.to_parquet(
                feature_store_file_path,
                index=False
            )

            logging.info(
                f"Table '{table_name}' successfully saved into feature store"
            )

            return dataframe

        except Exception as e:

            raise SocException(e, sys) from e

    def export_data_from_local(
        self,
        local_path: str,
        feature_store_file_path: str
    ) -> DataFrame:
        """
        Method Name :
            export_data_from_local

        Description :
            Alternative à export_data_into_feature_store, qui lit un
            fichier Parquet déjà présent en local (au lieu d'interroger
            PostgreSQL) et le copie dans le feature store du run courant.
            Utile en développement quand PostgreSQL est trop lent.

        Output :
            Data is returned as a pandas DataFrame.

        On Failure :
            Write an exception log and raise an exception.
        """

        try:

            logging.info(
                f"Reading local parquet file: {local_path}"
            )

            if not os.path.exists(local_path):
                raise FileNotFoundError(
                    f"Local file not found: {local_path}"
                )

            dataframe = pd.read_parquet(local_path)

            logging.info(
                f"Shape of dataframe from '{local_path}': {dataframe.shape}"
            )

            dir_path = os.path.dirname(feature_store_file_path)
            os.makedirs(dir_path, exist_ok=True)

            logging.info(
                f"Saving local data into feature store "
                f"file path: {feature_store_file_path}"
            )

            dataframe.to_parquet(
                feature_store_file_path,
                index=False
            )

            logging.info(
                "Local data successfully saved into feature store"
            )

            return dataframe

        except Exception as e:

            raise SocException(e, sys) from e

    def save_ingested_data(
        self,
        dataframe: DataFrame,
        file_path: str
    ) -> None:
        """
        Method Name :
            save_ingested_data

        Description :
            Sauvegarde un DataFrame déjà exporté (train ou test)
            dans le dossier 'ingested' de l'artifact. Aucun split
            n'est effectué : GUIDE_Train et GUIDE_Test sont deux
            jeux de données distincts déjà séparés à la source.

        On Failure :
            Write an exception log and raise an exception.
        """

        try:

            dir_path = os.path.dirname(file_path)
            os.makedirs(dir_path, exist_ok=True)

            dataframe.to_parquet(
                file_path,
                index=False
            )

            logging.info(
                f"Ingested data saved at: {file_path}"
            )

        except Exception as e:

            raise SocException(e, sys) from e

    def initiate_data_ingestion(
        self,
        use_local: bool = True
    ) -> DataIngestionArtifact:
        """
        Method Name :
            initiate_data_ingestion

        Description :
            Initie le composant d'ingestion : récupère les jeux
            train et test (soit depuis des fichiers Parquet locaux
            si use_local=True, soit depuis PostgreSQL sinon), chacun
            vers son propre fichier feature store, puis les copie
            dans le dossier 'ingested' de l'artifact. Pas de split
            train/test ici, les deux bases existent déjà séparément.

        Output :
            Train and test sets are returned as
            DataIngestionArtifact.

        On Failure :
            Write an exception log and raise an exception.
        """

        logging.info(
            "Entered initiate_data_ingestion method "
            "of DataIngestion class"
        )

        try:

            if use_local:

                logging.info(
                    "Ingestion mode: LOCAL (fichiers Parquet locaux)"
                )

                train_dataframe = self.export_data_from_local(
                    local_path=self.data_ingestion_config.local_train_path,
                    feature_store_file_path=
                    self.data_ingestion_config.train_feature_store_file_path
                )

                test_dataframe = self.export_data_from_local(
                    local_path=self.data_ingestion_config.local_test_path,
                    feature_store_file_path=
                    self.data_ingestion_config.test_feature_store_file_path
                )

            else:

                logging.info(
                    "Ingestion mode: POSTGRESQL"
                )

                train_dataframe = self.export_data_into_feature_store(
                    table_name=self.data_ingestion_config.train_table_name,
                    feature_store_file_path=
                    self.data_ingestion_config.train_feature_store_file_path
                )

                test_dataframe = self.export_data_into_feature_store(
                    table_name=self.data_ingestion_config.test_table_name,
                    feature_store_file_path=
                    self.data_ingestion_config.test_feature_store_file_path
                )

            logging.info(
                "Got the training and testing data"
            )

            self.save_ingested_data(
                dataframe=train_dataframe,
                file_path=self.data_ingestion_config.training_file_path
            )

            self.save_ingested_data(
                dataframe=test_dataframe,
                file_path=self.data_ingestion_config.testing_file_path
            )

            logging.info(
                "Exited initiate_data_ingestion method "
                "of DataIngestion class"
            )

            data_ingestion_artifact = DataIngestionArtifact(
                train_file_path=
                self.data_ingestion_config.training_file_path,

                test_file_path=
                self.data_ingestion_config.testing_file_path
            )

            logging.info(
                f"Data ingestion artifact: "
                f"{data_ingestion_artifact}"
            )

            return data_ingestion_artifact

        except Exception as e:

            raise SocException(e, sys) from e