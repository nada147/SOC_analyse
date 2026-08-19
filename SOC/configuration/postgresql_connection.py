import sys
import os

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError

from SOC.exception import SocException
from SOC.logger import logging

from SOC.constants import (
    DATABASE_NAME,
    DATABASE_USER,
    DATABASE_HOST,
    DATABASE_PORT,
    SOC_POSTGRES_PASSWORD_KEY
)

load_dotenv()

class PostgreSQLClient:

    engine = None

    def __init__(
        self,
        database_name=DATABASE_NAME,
        database_user=DATABASE_USER,
        database_host=DATABASE_HOST,
        database_port=DATABASE_PORT
    ) -> None:

        try:

            if PostgreSQLClient.engine is None:

                database_password = os.getenv(
                    SOC_POSTGRES_PASSWORD_KEY
                )

                if database_password is None:
                    raise Exception(
                        f"Environment variable "
                        f"'{SOC_POSTGRES_PASSWORD_KEY}' is not set."
                    )

                database_url = (
                    f"postgresql+psycopg2://"
                    f"{database_user}:{database_password}"
                    f"@{database_host}:{database_port}"
                    f"/{database_name}"
                )

                PostgreSQLClient.engine = create_engine(
                    database_url
                )

            self.engine = PostgreSQLClient.engine

            self.database_name = database_name
            self.database_user = database_user
            self.database_host = database_host
            self.database_port = database_port

            logging.info(
                "PostgreSQL connection successful"
            )

        except SQLAlchemyError as e:

            logging.error(
                "PostgreSQL connection failed"
            )

            raise SocException(e, sys) from e

        except Exception as e:

            logging.error(
                "PostgreSQL configuration failed"
            )

            raise SocException(e, sys) from e