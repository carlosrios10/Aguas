"""Schema discovery and parquet helpers for the AquaData dashboard."""

import json
import math
import os
import tempfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as parquet
from pandas.api.types import is_datetime64_any_dtype, is_numeric_dtype


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_DIR = PROJECT_ROOT / "data" / "historico"
SCHEMA_PATH = HISTORICAL_DIR / "aquadata_schema.json"

DATASETS = {
    "consumos": {
        "label": "Consumos",
        "path": HISTORICAL_DIR / "df_consumos_raw.parquet",
        "required_fields": ["instalacion", "consumo_medido", "date", "categoria"],
        "date_field": "date",
        "filter_excluded_fields": ["instalacion", "consumo_medido", "date"],
        "filter_value_fields": ["actividad"],
    },
    "inspecciones": {
        "label": "Inspecciones",
        "path": HISTORICAL_DIR / "df_inspecciones_raw.parquet",
        "required_fields": ["instalacion", "date", "is_fraud"],
        "date_field": "date",
        "filter_excluded_fields": ["instalacion", "date", "is_fraud"],
    },
}

SCHEMA_VERSION = 2
LOW_CARDINALITY_LIMIT = 100


def _json_scalar(value):
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _profile_column(name, series, include_values=False):
    cardinality = int(series.nunique(dropna=True))
    numeric = is_numeric_dtype(series.dtype)
    datetime = is_datetime64_any_dtype(series.dtype)
    values = []

    if cardinality < LOW_CARDINALITY_LIMIT or include_values:
        values = [_json_scalar(value) for value in series.dropna().unique()]
        values.sort(key=lambda value: str(value))

    profile = {
        "name": name,
        "dtype": str(series.dtype),
        "kind": "datetime" if datetime else ("numeric" if numeric else "categorical"),
        "cardinality": cardinality,
        "filterable": numeric or cardinality < LOW_CARDINALITY_LIMIT or include_values,
        "values": values,
    }

    if numeric or datetime:
        minimum = series.min()
        maximum = series.max()
        profile["minimum"] = _json_scalar(minimum) if pd.notna(minimum) else None
        profile["maximum"] = _json_scalar(maximum) if pd.notna(maximum) else None

    return profile


def _scan_dataset(dataset_id, config):
    path = Path(config["path"])
    if not path.is_file():
        raise FileNotFoundError("No se encontró el parquet requerido: {}".format(path))

    parquet_file = parquet.ParquetFile(str(path))
    metadata = parquet_file.metadata.metadata or {}
    pandas_metadata = metadata.get(b"pandas")
    index_columns = set()
    if pandas_metadata:
        index_columns = {
            column
            for column in json.loads(pandas_metadata).get("index_columns", [])
            if isinstance(column, str)
        }
    stat = path.stat()
    extra_value_fields = set(config.get("filter_value_fields", []))
    column_names = [
        name for name in parquet_file.schema.names if name not in index_columns
    ]
    return {
        "label": config["label"],
        "path": str(path),
        "source_size": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "row_count": int(parquet_file.metadata.num_rows),
        "required_fields": config["required_fields"],
        "date_field": config["date_field"],
        "columns": [
            _profile_column(
                name,
                pd.read_parquet(str(path), columns=[name])[name],
                include_values=name in extra_value_fields,
            )
            for name in column_names
        ],
    }


def _schema_is_current(schema, schema_path):
    if schema.get("version") != SCHEMA_VERSION:
        return False

    datasets = schema.get("datasets", {})
    for dataset_id, config in DATASETS.items():
        path = Path(config["path"])
        if not path.is_file():
            raise FileNotFoundError("No se encontró el parquet requerido: {}".format(path))

        dataset_info = datasets.get(dataset_id)
        if not dataset_info:
            return False

        stat = path.stat()
        if (
            dataset_info.get("source_size") != stat.st_size
            or dataset_info.get("source_mtime_ns") != stat.st_mtime_ns
        ):
            return False

    return Path(schema_path).is_file()


def build_schema():
    return {
        "version": SCHEMA_VERSION,
        "datasets": {
            dataset_id: _scan_dataset(dataset_id, config)
            for dataset_id, config in DATASETS.items()
        },
    }


def ensure_schema(schema_path=SCHEMA_PATH, force=False):
    """Create the schema JSON when absent or stale and return its contents."""
    schema_path = Path(schema_path)
    if not force and schema_path.is_file():
        with schema_path.open("r", encoding="utf-8") as schema_file:
            schema = json.load(schema_file)
        if _schema_is_current(schema, schema_path):
            return schema

    schema = build_schema()
    schema_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(schema_path.parent),
            delete=False,
        ) as schema_file:
            json.dump(schema, schema_file, ensure_ascii=False, indent=2, allow_nan=False)
            schema_file.write("\n")
            temporary_path = schema_file.name
        os.replace(temporary_path, str(schema_path))
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.remove(temporary_path)

    return schema


def load_parquet(path, columns=None):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("No se encontró el parquet: {}".format(path))
    frame = pd.read_parquet(str(path), columns=columns)
    for column in frame.select_dtypes(include=["object"]).columns:
        if frame[column].nunique(dropna=True) <= 100000:
            frame[column] = frame[column].astype("category")
    return frame


def field_profiles(dataset_schema):
    return {
        profile["name"]: profile
        for profile in dataset_schema.get("columns", [])
    }
