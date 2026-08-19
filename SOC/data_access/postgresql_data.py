import sys
from typing import Iterator

import pandas as pd

from SOC.configuration.postgresql_connection import PostgreSQLClient
from SOC.constants import DATABASE_NAME
from SOC.exception import SocException
from SOC.logger import logging


class SOCData:
    """
    This class is responsible for exporting data
    from PostgreSQL database as pandas DataFrames.

    The data is read by chunks to avoid loading
    the entire GUIDE dataset into memory.
    """

    def __init__(self):
        try:

            self.postgresql_client = PostgreSQLClient(
                database_name=DATABASE_NAME
            )

            logging.info(
                "SOCData initialized successfully"
            )

        except Exception as e:

            raise SocException(e, sys) from e


    def export_table_as_dataframe(
        self,
        table_name: str
    ) -> pd.DataFrame:
        """
        Export the entire PostgreSQL table as a DataFrame.

        WARNING:
        This method loads the entire table into memory.
        It should NOT be used for the large Microsoft GUIDE dataset.

        Parameters
        ----------
        table_name : str
            Name of the PostgreSQL table.

        Returns
        -------
        pd.DataFrame
            Complete table as a DataFrame.
        """

        try:

            logging.info(
                f"Reading complete table '{table_name}' "
                "from PostgreSQL"
            )

            query = f'SELECT * FROM "{table_name}"'

            dataframe = pd.read_sql(
                query,
                self.postgresql_client.engine
            )

            logging.info(
                f"Data successfully loaded. "
                f"Shape: {dataframe.shape}"
            )

            return dataframe

        except Exception as e:

            raise SocException(e, sys) from e


    def export_table_in_chunks(
        self,
        table_name: str,
        chunksize: int = 50000
    ) -> Iterator[pd.DataFrame]:
        """
        Export PostgreSQL table by chunks.

        This method is recommended for the Microsoft GUIDE
        dataset because the complete dataset is too large
        to load into memory at once.

        Parameters
        ----------
        table_name : str
            Name of the PostgreSQL table.

        chunksize : int
            Number of rows loaded into memory at each iteration.

        Returns
        -------
        Iterator[pd.DataFrame]
            Iterator containing DataFrames of chunks.
        """

        try:

            logging.info(
                f"Reading table '{table_name}' "
                f"from PostgreSQL in chunks of {chunksize} rows"
            )

            query = f'SELECT * FROM "{table_name}"'

            chunks = pd.read_sql(
                query,
                self.postgresql_client.engine,
                chunksize=chunksize
            )

            return chunks

        except Exception as e:

            raise SocException(e, sys) from e