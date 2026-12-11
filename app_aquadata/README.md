# AquaData web

Interfaz local construida con Streamlit. La aplicación importa las funciones
existentes del proyecto y no modifica los módulos de ETL ni de modelado.

## Inicio

Desde la raíz del proyecto, activa el entorno `AquaData2` y ejecuta:

```powershell
conda activate AquaData2
python -m pip install -r requirements.txt
python -m streamlit run app_aquadata\app.py
```

La primera ejecución crea `data\historico\aquadata_schema.json`; se vuelve a
generar si cambia el tamaño o la fecha de modificación de cualquiera de los dos
parquet de origen. Se puede forzar su regeneración eliminando ese JSON.

Los botones de actualización incorporan los ficheros de entrada disponibles en
`data\consumo` o `data\inspecciones` y los mueven a `data\procesados`, además
de actualizar sus respectivos parquet. Los botones de Entrenamiento e Inferencia
ejecutan las funciones ETL y de modelado actuales y presentan sus mensajes y
errores en el panel de log.
