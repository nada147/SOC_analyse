import os
import sys
import typing

import numpy as np
import dill
import yaml
from pandas import DataFrame

from SOC.exception import SocException
from SOC.logger import logging
import json
import dataclasses


def save_artifact(artifact, file_path: str) -> None:
    """
    Sauvegarde un artefact (dataclass) en JSON à un emplacement fixe,
    pour permettre de le recharger sans relancer l'étape.
    """
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "w") as f:
            json.dump(dataclasses.asdict(artifact), f, indent=2, default=str)
    except Exception as e:
        raise SocException(e, sys) from e


def load_artifact(file_path: str, artifact_class):
    """
    Recharge un artefact précédemment sauvegardé, et vérifie que
    les fichiers qu'il référence existent toujours sur disque.
    Retourne None si le checkpoint est absent ou invalide.

    Reconstruit aussi les champs dont le type déclaré est lui-même une
    dataclass (ex. ModelTrainerArtifact.train_metric_artifact ->
    ClassificationMetricArtifact) : json.load ne renvoie qu'un dict brut pour
    ces champs, `artifact_class(**data)` se contenterait sinon d'assigner ce
    dict là où le reste du code attend une instance.
    """
    try:
        if not os.path.exists(file_path):
            return None

        with open(file_path, "r") as f:
            data = json.load(f)

        type_hints = typing.get_type_hints(artifact_class)
        for artifact_field in dataclasses.fields(artifact_class):
            field_type = type_hints.get(artifact_field.name)

            # Optional[SomeDataclass] (Union[SomeDataclass, None]) : on
            # déballe l'Union pour retrouver le type dataclass sous-jacent.
            if typing.get_origin(field_type) is typing.Union:
                non_none = [a for a in typing.get_args(field_type) if a is not type(None)]
                if len(non_none) == 1:
                    field_type = non_none[0]

            if dataclasses.is_dataclass(field_type) and isinstance(data.get(artifact_field.name), dict):
                data[artifact_field.name] = field_type(**data[artifact_field.name])

        artifact = artifact_class(**data)

        # Vérifie que chaque champ *_file_path référencé existe toujours
        for field_name, value in dataclasses.asdict(artifact).items():
            if field_name.endswith("_file_path") and value is not None:
                if not os.path.exists(value):
                    logging.warning(
                        f"Checkpoint invalide : {value} n'existe plus. "
                        f"Réexécution nécessaire."
                    )
                    return None

        return artifact

    except Exception as e:
        raise SocException(e, sys) from e

def read_yaml_file(file_path: str) -> dict:
    try:
        with open(file_path, "rb") as yaml_file:
            return yaml.safe_load(yaml_file)
    except Exception as e:
        raise SocException(e, sys) from e


def write_yaml_file(file_path: str, content: object, replace: bool = False) -> None:
    try:
        if replace and os.path.exists(file_path):
            os.remove(file_path)

        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        with open(file_path, "w") as file:
            yaml.dump(content, file)

    except Exception as e:
        raise SocException(e, sys) from e



def load_object(file_path: str) -> object:
    logging.info("Entered the load_object method of utils")

    try:

        with open(file_path, "rb") as file_obj:
            obj = dill.load(file_obj)

        logging.info("Exited the load_object method of utils")

        return obj

    except Exception as e:
        raise SocException(e, sys) from e


def save_numpy_array_data(file_path: str, array: np.array):
    """
    Save numpy array data to file
    file_path: str location of file to save
    array: np.array data to save
    """
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)
        with open(file_path, 'wb') as file_obj:
            np.save(file_obj, array)
    except Exception as e:
        raise SocException(e, sys) from e
    



def load_numpy_array_data(file_path: str) -> np.array:
    """
    load numpy array data from file
    file_path: str location of file to load
    return: np.array data loaded
    """
    try:
        with open(file_path, 'rb') as file_obj:
            return np.load(file_obj)
    except Exception as e:
        raise SocException(e, sys) from e




def save_object(file_path: str, obj: object) -> None:
    logging.info("Entered the save_object method of utils")

    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)

        logging.info("Exited the save_object method of utils")

    except Exception as e:
        raise SocException(e, sys) from e



def drop_columns(df: DataFrame, cols: list)-> DataFrame:

    """
    drop the columns form a pandas DataFrame
    df: pandas DataFrame
    cols: list of columns to be dropped
    """
    logging.info("Entered drop_columns methon of utils")

    try:
        df = df.drop(columns=cols, axis=1)

        logging.info("Exited the drop_columns method of utils")
        
        return df
    except Exception as e:
        raise SocException(e, sys) from e


def save_dataframe_parquet(
    file_path: str,
    dataframe: DataFrame
) -> None:

    try:
        os.makedirs(
            os.path.dirname(file_path),
            exist_ok=True
        )

        dataframe.to_parquet(
            file_path,
            index=False
        )

    except Exception as e:
        raise SocException(e, sys) from e


def load_dataframe(file_path: str) -> DataFrame:

    logging.info(f"Loading dataframe from {file_path}")

    try:

        return pd.read_csv(file_path)

    except Exception as e:
        raise SocException(e, sys) from e



