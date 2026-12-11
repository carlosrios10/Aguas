"""Local Streamlit dashboard for AquaData."""

import io
import re
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app_aquadata.data_catalog import (
    DATASETS,
    HISTORICAL_DIR,
    SCHEMA_PATH,
    ensure_schema,
    field_profiles,
    load_parquet,
)
from app_aquadata.workflows import run_workflow


SERIES_FEATURES_PATH = HISTORICAL_DIR / "df_series_features_train.parquet"
SERIES_COLUMNS_PATTERN = re.compile(r"^(\d+)_anterior$")


class LogWriter(io.StringIO):
    def __init__(self, placeholder):
        super(LogWriter, self).__init__()
        self.placeholder = placeholder

    def write(self, text):
        written = super(LogWriter, self).write(text)
        if "\n" in text or "\r" in text:
            self.placeholder.code(self.getvalue())
        return written

    def flush(self):
        self.placeholder.code(self.getvalue())


@st.cache_data(show_spinner=False, max_entries=5, ttl=3600)
def _read_parquet_cached(path, modified_time, columns):
    del modified_time
    return load_parquet(path, columns=columns)


def _read_parquet(path, columns=None):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("No se encontró el parquet: {}".format(path))
    selected_columns = tuple(columns) if columns is not None else None
    return _read_parquet_cached(
        str(path), path.stat().st_mtime_ns, selected_columns
    )


def _parse_dates(values):
    if str(values.dtype) == "category":
        values = values.astype("object")
    return pd.to_datetime(values, errors="coerce")


def _date_filter(frame, field, key):
    if field not in frame.columns:
        st.warning("No está disponible la columna de fechas «{}».".format(field))
        return frame

    dates = _parse_dates(frame[field]).dropna()
    if dates.empty:
        st.warning("No se encontraron fechas válidas en «{}».".format(field))
        return frame.iloc[0:0]

    minimum = dates.min().date()
    maximum = dates.max().date()
    selected = st.date_input(
        "Período (desde / hasta)",
        value=(minimum, maximum),
        min_value=minimum,
        max_value=maximum,
        key=key,
    )
    if not isinstance(selected, (tuple, list)) or len(selected) != 2:
        return frame

    start = pd.Timestamp(selected[0])
    end = pd.Timestamp(selected[1]) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    parsed = _parse_dates(frame[field])
    mask = parsed.between(start, end)
    if bool(mask.all()):
        return frame
    return frame.loc[mask]


def _schema_date_filter(dataset_schema, field, key):
    profile = field_profiles(dataset_schema).get(field)
    if not profile:
        raise ValueError("No existe la columna de fechas «{}» en el esquema.".format(field))

    minimum = pd.to_datetime(profile.get("minimum"), errors="coerce")
    maximum = pd.to_datetime(profile.get("maximum"), errors="coerce")
    if pd.isna(minimum) or pd.isna(maximum):
        raise ValueError("No se encontraron fechas válidas para «{}».".format(field))

    minimum = minimum.date()
    maximum = maximum.date()
    selected = st.date_input(
        "Período (desde / hasta)",
        value=(minimum, maximum),
        min_value=minimum,
        max_value=maximum,
        key=key,
    )
    if isinstance(selected, (tuple, list)) and len(selected) == 2:
        return selected[0], selected[1]
    return minimum, maximum


def _additional_filter_controls(dataset_schema, key_prefix, excluded_fields):
    profiles = field_profiles(dataset_schema)
    candidates = [
        name
        for name, profile in profiles.items()
        if profile.get("filterable") and name not in excluded_fields
    ]
    if not candidates:
        return {}

    selections = {}
    with st.expander("Filtros adicionales"):
        selected_fields = st.multiselect(
            "Campos para filtrar",
            candidates,
            key="{}_fields".format(key_prefix),
        )
        for field in selected_fields:
            profile = profiles[field]
            if profile.get("kind") == "numeric":
                if profile.get("minimum") is None or profile.get("maximum") is None:
                    continue
                minimum = float(profile["minimum"])
                maximum = float(profile["maximum"])
                if minimum < maximum:
                    step = 1.0 if profile.get("dtype", "").startswith(("int", "uint")) else max(
                        (maximum - minimum) / 100.0, 0.01
                    )
                    selections[field] = (
                        "range",
                        st.slider(
                            field,
                            min_value=minimum,
                            max_value=maximum,
                            value=(minimum, maximum),
                            step=step,
                            key="{}_{}".format(key_prefix, field),
                        ),
                    )
            else:
                options = profile.get("values", [])
                if options:
                    selections[field] = (
                        "values",
                        st.multiselect(
                            field,
                            options,
                            default=[],
                            key="{}_{}".format(key_prefix, field),
                        ),
                    )
    return selections


def _apply_raw_filters(frame, date_field, selected_period, selections, dataset_schema):
    start = pd.Timestamp(selected_period[0])
    end = pd.Timestamp(selected_period[1]) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    dates = _parse_dates(frame[date_field])
    date_mask = dates.between(start, end)
    if not bool(date_mask.all()):
        frame = frame.loc[date_mask]

    profiles = field_profiles(dataset_schema)
    for field, (filter_kind, value) in selections.items():
        profile = profiles[field]
        if filter_kind == "range":
            profile_range = (
                float(profile["minimum"]),
                float(profile["maximum"]),
            )
            if value != profile_range:
                numeric = pd.to_numeric(frame[field], errors="coerce")
                frame = frame.loc[numeric.between(value[0], value[1])]
        elif value and len(value) < len(profile.get("values", [])):
            frame = frame.loc[frame[field].isin(value)]

    return frame


def _with_month(frame, date_field):
    monthly = frame.copy()
    monthly["_month"] = _parse_dates(monthly[date_field]).dt.to_period("M").dt.to_timestamp()
    return monthly.loc[monthly["_month"].notna()].copy()


def _display_chart(frame, chart_style):
    figure, axis = plt.subplots(figsize=(10, 4))
    plot_options = {
        "kind": "bar" if chart_style == "Barras" else "line",
        "ax": axis,
    }
    if chart_style != "Barras":
        plot_options["marker"] = "o"
    frame.plot(**plot_options)
    axis.set_xlabel("Período")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)


def _render_field_chart(frame, field, dataset_schema, date_field, chart_style):
    profiles = field_profiles(dataset_schema)
    profile = profiles.get(field, {})
    monthly = _with_month(frame, date_field)
    if monthly.empty:
        st.info("No hay registros con fecha válida en el período.")
        return

    if profile.get("kind") == "numeric":
        monthly[field] = pd.to_numeric(monthly[field], errors="coerce")
        result = monthly.groupby("_month")[field].agg(["mean", "max", "min"])
        result.columns = ["Promedio", "Máximo", "Mínimo"]
    else:
        top_values = frame[field].value_counts().head(10).index
        monthly["_value"] = monthly[field].astype(str)
        monthly = monthly.loc[monthly["_value"].isin([str(value) for value in top_values])]
        result = monthly.groupby(["_month", "_value"]).size().unstack(fill_value=0)
        result = result.rename(columns=str)

    if result.empty:
        st.info("No hay valores para mostrar con los filtros seleccionados.")
    else:
        _display_chart(result, chart_style)


def _render_consumption_charts(frame, dataset_schema, view, other_field, chart_style):
    monthly = _with_month(frame, "date")
    if monthly.empty:
        st.info("No hay registros con fecha válida en el período.")
        return

    if view == "Instalaciones por mes":
        if "instalacion" not in monthly.columns:
            st.warning("No está disponible la columna «instalacion».")
            return
        result = monthly.groupby("_month")["instalacion"].nunique().to_frame("Instalaciones")
        _display_chart(result, chart_style)
    elif view == "Consumo medido por mes":
        if "consumo_medido" not in monthly.columns:
            st.warning("No está disponible la columna «consumo_medido».")
            return
        monthly["consumo_medido"] = pd.to_numeric(monthly["consumo_medido"], errors="coerce")
        result = monthly.groupby("_month")["consumo_medido"].agg(["mean", "max", "min"])
        result.columns = ["Promedio", "Máximo", "Mínimo"]
        _display_chart(result, chart_style)
    else:
        _render_field_chart(frame, other_field, dataset_schema, "date", chart_style)


def _render_inspection_charts(frame, dataset_schema, view, other_field, chart_style):
    monthly = _with_month(frame, "date")
    if monthly.empty:
        st.info("No hay registros con fecha válida en el período.")
        return

    if view == "Instalaciones por mes":
        if "instalacion" not in monthly.columns:
            st.warning("No está disponible la columna «instalacion».")
            return
        result = monthly.groupby("_month")["instalacion"].nunique().to_frame("Instalaciones")
        _display_chart(result, chart_style)
    elif view in ("Conteo mensual de is_fraud", "Porcentaje mensual de positivos"):
        if "is_fraud" not in monthly.columns:
            st.warning("No está disponible la columna «is_fraud».")
            return
        monthly["_label"] = pd.to_numeric(monthly["is_fraud"], errors="coerce")
        labeled = monthly.loc[monthly["_label"].isin([0, 1])]
        counts = labeled.groupby(["_month", "_label"]).size().unstack(fill_value=0)
        for label in (0, 1):
            if label not in counts.columns:
                counts[label] = 0
        counts = counts[[0, 1]].rename(columns={0: "No fraude (0)", 1: "Fraude (1)"})
        if view == "Conteo mensual de is_fraud":
            _display_chart(counts, chart_style)
        else:
            denominator = counts.sum(axis=1).replace(0, float("nan"))
            positive_percentage = (counts["Fraude (1)"] / denominator * 100).to_frame(
                "Positivos (%)"
            )
            _display_chart(positive_percentage, chart_style)
    else:
        _render_field_chart(frame, other_field, dataset_schema, "date", chart_style)


def _execute_workflow(action, label, placeholder, log_key, section_key=None):
    writer = LogWriter(placeholder)
    succeeded = False
    try:
        with st.spinner("{} en ejecución...".format(label)):
            with redirect_stdout(writer), redirect_stderr(writer):
                run_workflow(action)
        succeeded = True
        st.success("{} finalizado.".format(label))
    except Exception as error:
        traceback.print_exc(file=writer)
        st.error("{} falló: {}: {}".format(label, type(error).__name__, error))
    finally:
        writer.flush()
        output = writer.getvalue()
        placeholder.empty()
        st.session_state[log_key] = output
        if section_key:
            st.session_state[
                "workflow_latest_{}".format(section_key)
            ] = output
    return succeeded


def _render_data_refresh_button(dataset_id, label, action):
    warning = (
        "La importación puede escribir el parquet histórico y mover los archivos "
        "de entrada a la carpeta «procesados»."
    )
    clicked = st.button(
        "Actualizar Datos",
        key="refresh_{}".format(dataset_id),
        help=warning,
    )
    log_key = "log_refresh_{}".format(dataset_id)
    st.markdown("##### Log de ejecución — {}".format(label))
    live_log = st.empty()
    if clicked:
        if _execute_workflow(action, label, live_log, log_key):
            st.experimental_rerun()
    saved_log = st.session_state.get(log_key)
    st.code(saved_log if saved_log else "Sin ejecuciones todavía.")


def _render_raw_dataset(dataset_id, schema):
    config = DATASETS[dataset_id]
    dataset_schema = schema["datasets"][dataset_id]
    profiles = field_profiles(dataset_schema)
    st.subheader(config["label"])

    if dataset_id == "consumos":
        views = ["Instalaciones por mes", "Consumo medido por mes"]
        other_fields = [
            name
            for name, profile in profiles.items()
            if name not in ("instalacion", "date", "consumo_medido")
            and (
                profile.get("kind") == "numeric"
                or profile.get("values")
            )
        ]
        if other_fields:
            views.append("Estadística de otro campo")
        action = "refresh_consumption"
    else:
        views = [
            "Instalaciones por mes",
            "Conteo mensual de is_fraud",
            "Porcentaje mensual de positivos",
        ]
        other_fields = [
            name
            for name, profile in profiles.items()
            if name not in ("instalacion", "date", "is_fraud")
            and (profile.get("kind") == "numeric" or profile.get("values"))
        ]
        if other_fields:
            views.append("Estadística de otro campo")
        action = "refresh_inspections"

    filter_column, chart_controls_column = st.columns(2)
    with filter_column:
        try:
            selected_period = _schema_date_filter(
                dataset_schema, config["date_field"], "period_{}".format(dataset_id)
            )
        except ValueError as error:
            st.error(str(error))
            return

        filter_selections = _additional_filter_controls(
            dataset_schema,
            dataset_id,
            excluded_fields=config["filter_excluded_fields"],
        )
    with chart_controls_column:
        chart_style = st.selectbox(
            "Tipo de gráfica",
            ["Línea", "Barras"],
            key="chart_style_{}".format(dataset_id),
        )
        view = st.selectbox(
            "Visualización",
            views,
            key="{}_view".format(dataset_id),
        )
        other_field = None
        if view == "Estadística de otro campo":
            other_field = st.selectbox(
                "Campo",
                other_fields,
                key="{}_other_field".format(dataset_id),
            )

    base_fields = [
        field for field in config["required_fields"]
        if field in profiles
    ]
    selected_columns = list(base_fields)
    selected_columns.extend(filter_selections.keys())
    if other_field:
        selected_columns.append(other_field)
    selected_columns = list(dict.fromkeys(selected_columns))

    try:
        frame = _read_parquet(config["path"], selected_columns)
    except (OSError, ValueError, ImportError) as error:
        st.error("No se pudo cargar {}: {}".format(config["label"], error))
        return

    if frame.empty:
        st.warning("El parquet de {} no contiene filas.".format(config["label"]))
        return

    filtered = _apply_raw_filters(
        frame,
        config["date_field"],
        selected_period,
        filter_selections,
        dataset_schema,
    )

    if dataset_id == "consumos":
        _render_consumption_charts(
            filtered, dataset_schema, view, other_field, chart_style
        )
    else:
        _render_inspection_charts(
            filtered, dataset_schema, view, other_field, chart_style
        )
        positive_rate = _positive_rate(filtered, "is_fraud")
        if positive_rate is not None:
            st.metric("Porcentaje de positivos", "{:.2%}".format(positive_rate))

    _render_data_refresh_button(dataset_id, config["label"], action)


def _positive_rate(frame, field):
    if field not in frame.columns:
        return None
    values = pd.to_numeric(frame[field], errors="coerce")
    labeled = values[values.isin([0, 1])]
    if labeled.empty:
        return None
    return float(labeled.eq(1).mean())


def _series_columns(frame):
    matches = []
    for name in frame.columns:
        match = SERIES_COLUMNS_PATTERN.match(str(name))
        if match:
            matches.append((int(match.group(1)), name))
    return [name for _, name in sorted(matches, reverse=True)]


def _render_series_features():
    st.header("Series de consumo etiquetadas")
    try:
        frame = _read_parquet(SERIES_FEATURES_PATH)
    except (OSError, ValueError, ImportError) as error:
        st.warning(
            "No se encontró o no se pudo cargar df_series_features_train.parquet: "
            "{}".format(error)
        )
        return

    if frame.empty:
        st.warning("El dataset de series no contiene filas.")
        return

    if "date_fiscalizacion" in frame.columns:
        filtered = _date_filter(frame, "date_fiscalizacion", "series_period")
    else:
        st.warning("No está disponible la columna «date_fiscalizacion».")
        filtered = frame.copy()

    controls = st.columns(2)
    with controls[0]:
        if "ult_categoria" in filtered.columns:
            categories = sorted(
                filtered["ult_categoria"].dropna().unique().tolist(),
                key=lambda value: str(value),
            )
            selected_categories = st.multiselect(
                "Última categoría",
                categories,
                default=[],
                key="series_categories",
            )
            if selected_categories:
                filtered = filtered.loc[
                    filtered["ult_categoria"].isin(selected_categories)
                ].copy()
    with controls[1]:
        installation = st.text_input(
            "Instalación individual (opcional)",
            key="series_installation",
        ).strip()

    series_columns = _series_columns(filtered)
    if not series_columns:
        st.error("No se encontraron columnas con el patrón «N_anterior».")
        return
    if filtered.empty:
        st.info("No hay series para los filtros seleccionados.")
        return

    label_field = "target" if "target" in filtered.columns else "is_fraud"
    positive_rate = _positive_rate(filtered, label_field)
    metrics = st.columns(2)
    metrics[0].metric("Series en el grupo", "{:,}".format(len(filtered)))
    if positive_rate is not None:
        metrics[1].metric("Porcentaje de positivos", "{:.2%}".format(positive_rate))

    choices = [
        "Promedio",
        "Mediana",
        "Máximo",
        "Mínimo",
        "Promedio + mínimo/máximo",
        "Mediana + P10/P90",
    ]
    summary = st.selectbox(
        "Indicador de la serie",
        choices,
        key="series_summary",
    )
    values = filtered[series_columns].apply(pd.to_numeric, errors="coerce")
    summary_frame = pd.DataFrame(index=series_columns)

    if summary in ("Promedio", "Promedio + mínimo/máximo"):
        summary_frame["Promedio"] = values.mean(axis=0)
    if summary == "Mediana" or summary == "Mediana + P10/P90":
        summary_frame["Mediana"] = values.median(axis=0)
    if summary == "Máximo":
        summary_frame["Máximo"] = values.max(axis=0)
    if summary == "Mínimo":
        summary_frame["Mínimo"] = values.min(axis=0)
    if summary == "Promedio + mínimo/máximo":
        summary_frame["Mínimo"] = values.min(axis=0)
        summary_frame["Máximo"] = values.max(axis=0)
    if summary == "Mediana + P10/P90":
        summary_frame["P10"] = values.quantile(0.10, axis=0)
        summary_frame["P90"] = values.quantile(0.90, axis=0)

    summary_frame.index = [
        "{}_anterior".format(SERIES_COLUMNS_PATTERN.match(column).group(1))
        for column in summary_frame.index
    ]
    summary_frame.index.name = "Período"
    _display_chart(summary_frame, "Línea")

    if installation:
        if "instalacion" not in filtered.columns:
            st.warning("No está disponible la columna «instalacion».")
        else:
            match = filtered.loc[
                filtered["instalacion"].astype(str) == installation
            ]
            if match.empty:
                st.info("La instalación no aparece en el grupo filtrado.")
            else:
                individual = match.iloc[0][series_columns]
                individual_frame = pd.DataFrame(
                    {"Consumo": pd.to_numeric(individual, errors="coerce").values},
                    index=summary_frame.index,
                )
                st.caption("Serie individual: {}".format(installation))
                _display_chart(individual_frame, "Línea")


def _render_actions_section(title, actions):
    st.header(title)
    section_key = title.lower()
    button_column, log_column = st.columns([1, 2])
    live_log = log_column.empty()

    with button_column:
        for action_key, label in actions:
            if st.button(label, key="run_{}".format(action_key)):
                _execute_workflow(
                    action_key,
                    label,
                    live_log,
                    "workflow_log_{}".format(action_key),
                    section_key=section_key,
                )

    with log_column:
        st.subheader("Log de ejecución")
        latest_log = st.session_state.get(
            "workflow_latest_{}".format(section_key), ""
        )
        st.code(latest_log)


def main():
    st.set_page_config(page_title="AquaData", layout="wide")
    st.title("AquaData")

    try:
        with st.spinner("Verificando el esquema de los datasets..."):
            schema = ensure_schema(SCHEMA_PATH)
    except (OSError, ValueError, ImportError) as error:
        st.error("No se pudo preparar el esquema de datos: {}".format(error))
        st.stop()

    st.caption(
        "Esquema de filtros: {}".format(SCHEMA_PATH)
    )

    consumption_column, inspection_column = st.columns(2)
    with consumption_column:
        _render_raw_dataset("consumos", schema)
    with inspection_column:
        _render_raw_dataset("inspecciones", schema)

    _render_series_features()

    _render_actions_section(
        "Entrenamiento",
        [
            ("training_series", "Generar series etiquetadas"),
            ("training_dataset", "Generar dataset de entrenamiento"),
            ("train_model", "Entrenar modelo"),
        ],
    )
    _render_actions_section(
        "Inferencia",
        [
            ("inference_series", "Generar series del último mes"),
            ("inference_report", "Generar reporte RIR"),
        ],
    )


if __name__ == "__main__":
    main()
