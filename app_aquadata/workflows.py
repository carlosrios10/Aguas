"""Adapters for the existing AquaData ETL and model workflows."""

import importlib
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_legacy_module(module_name):
    project_root = str(PROJECT_ROOT)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    module = importlib.import_module(module_name)
    module_directory = Path(module.__file__).resolve().parent

    # The existing workflow paths are relative to a working directory two
    # levels below the project root. Anchor them to each source module instead.
    for name, value in list(vars(module).items()):
        if name.startswith("nombre_") and isinstance(value, str):
            path = Path(value)
            if not path.is_absolute():
                setattr(module, name, str((module_directory / path).resolve()))

    return module


def run_workflow(action):
    """Run one named legacy workflow action and return its result."""
    if action in ("refresh_consumption", "refresh_inspections", "training_series",
                  "training_dataset", "train_model", "inference_series",
                  "inference_report"):
        etl = _load_legacy_module("src.preprocessing.etl")
    else:
        raise ValueError("Acción de workflow desconocida: {}".format(action))

    if action in ("train_model", "inference_report"):
        train_predict = _load_legacy_module("src.modeling.train_predict")
    else:
        train_predict = None

    if action == "refresh_consumption":
        return etl.concatenar_nuevos_datos_consumo()
    if action == "refresh_inspections":
        return etl.concatenar_nuevos_datos_inspecciones()
    if action == "training_series":
        etl.etiquetar_consumos_inspecciones_train()
        etl.series_de_consumo_etiquetadas()
        return etl.cleaning_feature_engineering()
    if action == "training_dataset":
        return etl.feature_selection_dataset_entrenamiento()
    if action == "train_model":
        return train_predict.train_lgbm_model()
    if action == "inference_series":
        etl.series_de_consumo_mes_especifico()
        return etl.cleaning_feature_engineering_mes_especifico()
    if action == "inference_report":
        return train_predict.predicciones_mes()

    raise ValueError("Acción de workflow desconocida: {}".format(action))
