from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
import traceback


class PostgreSQLConnection:

    def __init__(self):

        self.database_url = (
            "postgresql+psycopg2://"
            "soc_user:soc_password"
            "@localhost:5433/soc_db"
        )

        self.engine = create_engine(
            self.database_url,
            pool_pre_ping=True
        )

    def test_connection(self):

        try:
            with self.engine.connect() as connection:

                result = connection.execute(
                    text("SELECT version();")
                )

                version = result.fetchone()[0]

                print("Connexion PostgreSQL réussie !")
                print("PostgreSQL :", version)

                return True

        except Exception as e:
            traceback.print_exc()
            return False


if __name__ == "__main__":

    database = PostgreSQLConnection()
    database.test_connection()