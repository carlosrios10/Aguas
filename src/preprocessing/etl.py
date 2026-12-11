import sys
import re
from datetime import datetime
import time
import pandas as pd
import numpy as np
import os
from tqdm import tqdm
from sklearn.pipeline import Pipeline
from src.preprocessing.preprocessing import llenar_val_vacios_ciclo, TsfelVars, ExtraVars
from src.modeling.feature_selection import feature_selection_by_constant, feature_selection_by_boruta
module_path = os.path.abspath(os.path.join('../../'))
if module_path not in sys.path:
    sys.path.append(module_path)

nombre_carpeta_datos = '../../data'
nombre_path_historico = nombre_carpeta_datos+'/historico/df_consumos_raw.parquet'
nombre_path_historico_inspecciones = nombre_carpeta_datos+'/historico/df_inspecciones_raw.parquet'
nombre_path_historico_datos_completos_etiquetados = nombre_carpeta_datos+'/historico/df_completo_etiquetado_train.parquet'
nombre_path_historico_series_etiquetadas = nombre_carpeta_datos+'/historico/df_series_etiquetadas_train.parquet'
nombre_path_historico_series_features = nombre_carpeta_datos+'/historico/df_series_features_train.parquet'
nombre_path_historico_features_selected = nombre_carpeta_datos+'/historico/features_selected.parquet'
nombre_path_historico_series_mes = nombre_carpeta_datos+'/historico/df_series_mes.parquet'
nombre_path_historico_series_features_mes = nombre_carpeta_datos+'/historico/df_series_features_mes.parquet'
nombre_path_historico_series_features_mes_parcial = nombre_carpeta_datos+'/historico/df_series_features_mes_parcial.parquet'
nombre_path_historico_series_features_mes_anterior = nombre_carpeta_datos+'/historico/df_series_features_mes_anterior.parquet'
nombre_path_historico_X = nombre_carpeta_datos+'/historico/X.parquet'
nombre_path_historico_Y = nombre_carpeta_datos+'/historico/Y.parquet'
nombre_carpeta_consumo = nombre_carpeta_datos+'/consumo'
nombre_carpeta_procesados = nombre_carpeta_datos+'/procesados'
nombre_carpeta_inspecciones = nombre_carpeta_datos+'/inspecciones'

variables_consumo = ['instalacion','mesfac','consumo_medido','consumo_facturado','actividad','desc_act','localidad',
                    'estado','desc_estado','tipo_servicio','tipo_calculo','con_formula','cant_conex','porcentaje',
                    'year','mes','date']
variables_categoricas_train = ['mes', 'bimestre', 'trimestre', 'cuatrimestre', 'semestre', 
                    'cant_categorias', 'ult_categoria', 'categ_mas_frecuente', 'cambios_categoria'
                    'actividad','localidad','estado','tipo_servicio','tipo_calculo','con_formula',
                    'cant_conex','porcentaje']
quitar_instalaciones_con_formula = True

def estandarizar_formato_fecha(df, columna):
    def convertir_fecha(fecha):
        if isinstance(fecha, str) and re.match(r'^\d{2}/\d{2}/\d{4}$', fecha):
            return fecha
        try:
            fecha_dt = pd.to_datetime(fecha, errors='coerce', dayfirst=True)
            if pd.isna(fecha_dt):
                return pd.NA
            return fecha_dt.strftime('%d/%m/%Y')
        except Exception:
            return pd.NA
    df[columna] = df[columna].apply(convertir_fecha)
    return df

def transform_raw_input_consumos(df, debug=False):
    '''
    CONVIERTE EL ARCHIVO EXCEL/CSV DE ENTRADA EN FORMATO DE Aguas del Norte AL FORMATO DE DATASET DE CONSUMO PARA UNIR CON LAS INSPECCIONES
    actividad será luego el campo categoria
    '''
    print('---Transformación de datos nuevos de consumo---')
    df.columns = df.columns.str.lower().str.strip()

    df.rename(columns={'id inm': 'instalacion','consumo real sum':'consumo_medido','consumo facturado sum':'consumo_facturado'}, inplace=True)
    df.rename(columns={'id act':'actividad','desc act':'desc_act','id loc':'localidad','id tipo estado':'estado'}, inplace=True)
    df.rename(columns={'desc tipo estado':'desc_estado','id tiposerviciofact':'tipo_servicio','tipo calculo':'tipo_calculo','con formula':'con_formula','cant conex':'cant_conex'}, inplace=True)
    
    if debug:
        print('Filtramos y transformamos columnas...')
    df = df.dropna(subset=['instalacion','periodo','consumo_medido']).drop_duplicates(subset=['instalacion','periodo'])
    df['instalacion'] = (
        df['instalacion']
        .astype(str).str.strip()
        .str.replace(r'\.0$', '', regex=True)
    )

    #periodo viene en formato YYYYMM
    df['year'] = df['periodo'].astype(str).str.slice(stop=4)
    df['mes'] = df['periodo'].astype(str).str.slice(start=4, stop=6)
    df['date']= df['mes'] + '-' + df['year']
    df.date = pd.to_datetime(df.date, errors='coerce')
    df['mesfac'] = df.mes.astype(str) + '/' + df.year.astype(str)

    campos_object = df[df.columns[df.dtypes == 'object']].dtypes.keys().to_list()
    for col in campos_object:
        df[col] = pd.Series(df[col], dtype=str)

    df['consumo_medido'] = pd.to_numeric(df['consumo_medido'], errors='coerce')
    df['consumo_facturado'] = pd.to_numeric(df['consumo_facturado'], errors='coerce')
    cols_int_a_str = ['tipo_servicio','actividad','porcentaje','localidad','estado','con_formula','cant_conex']
    for col in cols_int_a_str:
        df[col] = df[col].astype(str)

    df.dropna(subset=['instalacion','date','mesfac','consumo_medido'],inplace=True)
    df.drop_duplicates(subset=['instalacion','mesfac'], keep='last', inplace=True)
    
    if debug:
        print('Seleccionamos columnas finales...')
    df = df[variables_consumo]
    
    print(f'Dimensiones raw input final: {df.shape}')
    if debug:
        print(f'Campos dataframe final: {df.columns}')
    print('---Finalizado: Transformación de datos nuevos de consumo---')
    return df

def concatenar_nuevos_datos_consumo(keep_months=60, save=True, debug=False):
    '''
    AÑADE NUEVOS DATOS DE CONSUMO AL HISTORICO COMPLETO:
        DEVUELVE DF_HISTORICO CON LOS ULTIMOS ARCHIVOS INCORPORADOS AL DATASET Y DF_INSTALACION_CUENTA CON MAPEO DE NUMCTA E INSTALACION
        Busca archivos nuevos en la carpeta de datos de consumo, y mueve esos archivos a la carpeta procesados
        Devuelve el df completo con los datos nuevos agregados
    save:
        Si es True, guarda el dataset actualizado en el path indicado y mueve los archivos procesados 
            a la carpeta procesados
        Si es False, no guarda nada ni mueve los archivos, solamente devuelve el df con los datos nuevos agregados
    '''
    print('---Importación de datos nuevos de consumos---')
    if os.path.exists(nombre_path_historico):
        df_historico = pd.read_parquet(nombre_path_historico)
    else:
        df_historico = pd.DataFrame()
    print(f'Tamaño original df datos histórico: {df_historico.shape}')
    contenido = os.listdir(nombre_carpeta_consumo)
    df_consumo = pd.DataFrame()
    for elemento in contenido:
        ruta_completa = os.path.join(nombre_carpeta_consumo, elemento)
        if os.path.isfile(ruta_completa):  # miramos si es fichero
            agregar = False
            if elemento[-4:].lower()=='.csv':
                df_in = pd.read_csv(ruta_completa, sep=';', dtype={'USUARIO': str}) # , encoding='latin-1', warn_bad_lines=True, error_bad_lines=False, lineterminator='\n'
                agregar = True
            elif elemento[-5:].lower()=='.xlsx':
                df_in = pd.read_excel(ruta_completa, engine='openpyxl')
                agregar = True
            if agregar:
                df_in = transform_raw_input_consumos(df_in)
                #df_consumo = df_consumo.append(pd.concat([df_in], axis=0, ignore_index=True), ignore_index=True)
                df_consumo = pd.concat([df_consumo, df_in], ignore_index=True)
                print(f'Añadido: {ruta_completa}')
                #MOVEMOS ARCHIVO A CARPETA PROCESADOS
                if save:
                    os.rename(os.path.join(nombre_carpeta_consumo, elemento), os.path.join(nombre_carpeta_procesados, elemento))
    print(f'Tamaño datos agregados: {df_consumo.shape}')
    
    # Para agregar campos al dataset final
    #if len(df_historico)>0 and 'ramo' not in df_historico.columns.tolist():
    #    df_historico['ramo'] = ''
    #    df_historico['ramo'] = df_historico['ramo'].astype('string[pyarrow]')
    #    df_historico = df_historico[ df_consumo.columns.tolist() ]
    # SI EL CONCAT DA PROBLEMA PUEDE SER PORQUE LOS TIPOS DE LAS COLUMNAS NO SON LOS MISMOS, O LOS NOMBRES NO LO SON
    if len(df_consumo) > 0:
        if debug:
            print(f'types historico: {df_historico.dtypes}')
            print(f'types nuevos: {df_consumo.dtypes}')
            for col in df_consumo.columns.tolist():
                print(f'nulos {col}: {df_consumo[col].isnull().sum()}')
        df_historico = pd.concat([df_historico,df_consumo.astype(df_historico.dtypes)])
    # RECONVERTIR A LOS TIPOS DE DATOS ORIGINALES STRING Y CATEGORY
    cols_string = ['mesfac', 'instalacion', 'year', 'mes']
    for col in cols_string:
        df_historico[col] = df_historico[col].astype(str)
    
    #REMOVER DATOS DE MÁS DE 60 MESES (TRES AÑOS)
    date_min = str(pd.to_datetime('today')- pd.DateOffset(months = keep_months))
    df_historico = df_historico[ df_historico['date']>= date_min]
    
    if save:
        df_historico.to_parquet(nombre_path_historico)
    print(f'Tamaño final df datos histórico: {df_historico.shape}')
    print(f'Cantidad total de Instalaciones: {df_historico.instalacion.nunique()}')
    print(f'Intervalo de fechas: {df_historico.date.min()} {df_historico.date.max()}')
    print('---Finalizado: Importación de datos nuevos de consumos---')
    return df_historico

def transform_raw_input_inspecciones(inspecciones=pd.DataFrame(), debug=False):
    '''
    CONVIERTE LOS ARCHIVOS EXCEL DE ENTRADA EN FORMATO DE AGUAS DEL NORTE AL FORMATO DE DATASET 
    DE INSPECCIONES PARA UNIR CON LOS CONSUMOS
    inspecciones: Datos de inspecciones realizadas
    '''

    # PROCESAMIENTO DE INSPECCIONES
    if len(inspecciones)>0:
        print('---Carga de datos de Inspecciones---')
        inspecciones.columns = inspecciones.columns.str.lower().str.strip()
        inspecciones = inspecciones[['usuario','periodo','resultado']]
        inspecciones['usuario'] = (
            inspecciones['usuario']
            .astype(str).str.strip()
            .str.replace(r'\.0$', '', regex=True)
        )
        inspecciones.dropna(subset=['usuario','periodo','resultado'], inplace=True)
        inspecciones['year'] = inspecciones.periodo.astype(str).str.slice(stop=4)
        inspecciones['mes'] = inspecciones.periodo.astype(str).str.slice(start=5,stop=7)
        inspecciones['date']= inspecciones['mes'] + '-' + inspecciones['year']
        inspecciones.date = pd.to_datetime(inspecciones.date, errors='coerce')
        inspecciones['mesmulta'] = inspecciones['mes'].astype(str).str.zfill(2) + '/' + inspecciones['year'].astype(str)
        inspecciones['is_fraud'] = np.where(inspecciones['resultado'] == 'Normal', 0, 1)
        inspecciones = inspecciones.sort_values(by=['is_fraud','date'],ascending=[True,True]).drop_duplicates(subset=['usuario','date'],keep='last')
        inspecciones.rename(columns={'usuario': 'instalacion'}, inplace=True)
        if debug:
            print(f'----inspecciones year: {inspecciones.year.value_counts()}')
            print(f'----inspecciones mes: {inspecciones.mes.value_counts()}')
            print(f'----inspecciones date: {inspecciones.date.value_counts()}')
            print(f'----inspecciones mesmulta: {inspecciones.mesmulta.value_counts()}')
            print(f'----inspecciones resultado: {inspecciones.resultado.value_counts()}')
            print(f'----inspecciones is_fraud: {inspecciones.is_fraud.value_counts()}')
            print(f'nulos: {inspecciones.isnull().sum()}')
        inspecciones = inspecciones[['instalacion','year','mes','date','mesmulta','is_fraud']]
        print(f'Dimensiones dataset Inspecciones: {inspecciones.shape}')

    return inspecciones

def concatenar_nuevos_datos_inspecciones(save=True, debug=False):
    '''
    AÑADE NUEVOS DATOS DE INSPECCIONES AL HISTORICO COMPLETO: DEVUELVE DF_INSPECCIONES CON LOS ULTIMOS ARCHIVOS 
    INCORPORADOS AL DATASET
    save:
        Si es True, guarda el dataset actualizado en el path indicado y mueve los archivos procesados 
            a la carpeta procesados
        Si es False, no guarda nada ni mueve los archivos, solamente devuelve el df con los datos nuevos agregados
    '''
    print('---Importación de datos nuevos de inspecciones---')
    if os.path.exists(nombre_path_historico_inspecciones):
        df_historico_inspecciones = pd.read_parquet(nombre_path_historico_inspecciones)
    else:
        df_historico_inspecciones = pd.DataFrame()
    print(f'Tamaño original df datos histórico inspecciones: {df_historico_inspecciones.shape}')
    if len(df_historico_inspecciones)>0:
        print(f'Fechas: {df_historico_inspecciones.date.min()} - {df_historico_inspecciones.date.max()}')

    contenidoInspecciones = os.listdir(nombre_carpeta_inspecciones)
    df_inspecciones = pd.DataFrame()
    for elemento in contenidoInspecciones:
        ruta_completa = os.path.join(nombre_carpeta_inspecciones, elemento)
        if os.path.isfile(ruta_completa):  # miramos si es fichero
            agregar = False
            if elemento[-4:].lower()=='.csv':
                df_in = pd.read_csv(ruta_completa,sep=';',dtype={'USUARIO': str},usecols=range(5), encoding='latin1')#,encoding='unicode_escape'
                agregar = True
            elif elemento[-4:].lower()=='.xls':
                df_in = pd.read_excel(ruta_completa)
                agregar = True
            elif elemento[-5:].lower()=='.xlsx':
                df_in = pd.read_excel(ruta_completa, engine='openpyxl')
                agregar = True
            if agregar:
                df_inspecciones = pd.concat([df_inspecciones, df_in], ignore_index=True)
                print(f'Añadido (Inspecciones): {ruta_completa}, shape: {df_in.shape}')
                #MOVEMOS ARCHIVO A CARPETA PROCESADOS
                if save:
                    os.rename(os.path.join(nombre_carpeta_inspecciones, elemento), os.path.join(nombre_carpeta_procesados, elemento))
    print(f'Tamaño datos agregados: {df_inspecciones.shape}')

    if len(df_inspecciones)>0:
        df_inspecciones_agregar = transform_raw_input_inspecciones(df_inspecciones,debug=debug)
        print(f'Tamaño datos nuevos de inspecciones: {df_inspecciones_agregar.shape}')
        df_historico_inspecciones = pd.concat([df_historico_inspecciones, df_inspecciones_agregar])
    else:
        print('--- No se agregaron datos nuevos de inspecciones/multas')
    print(f'Tamaño antes de depurar duplicados: {df_historico_inspecciones.shape}')
    df_historico_inspecciones.sort_values(by=['is_fraud','date'],ascending=[True,True], inplace=True)
    df_historico_inspecciones.drop_duplicates(subset=['instalacion','date'], keep='last', inplace=True)
    print(f'Tamaño final df datos histórico inspecciones: {df_historico_inspecciones.shape}')
    print('---Finalizado: Importación de datos nuevos de inspecciones---')
    if save:
        df_historico_inspecciones.to_parquet(nombre_path_historico_inspecciones)
    return df_historico_inspecciones

def etiquetar_consumos_inspecciones_train(df = None, df_fraudes = None, debug = False, save = True):
    '''
    CRUZAR DATOS DE CONSUMO CON INSPECCIONES REALIZADAS, PARA ETIQUETAR LOS CONSUMOS EN LAS CUENTAS INSPECCIONADAS
    GENERA DATASET DE CONSUMOS, CON SUS ETIQUETAS DE FRAUDE O NO FRAUDE (is_fraud)
    '''
    print('---Generación de datos de consumo etiquetados---')
    if df is None:
        df = pd.read_parquet(nombre_path_historico)
    if df_fraudes is None:
        df_fraudes = pd.read_parquet(nombre_path_historico_inspecciones)
    print(f'Tamaño original df datos histórico: {df.shape}')
    print(f'Tamaño original df datos histórico inspecciones: {df_fraudes.shape}')
    list_inst_dataset = df_fraudes.instalacion.unique().tolist()
    df_fraudes_completo = df[ df['instalacion'].isin(list_inst_dataset) ].drop_duplicates(subset=['instalacion','mesfac'])

    cols = ['instalacion','mesmulta','is_fraud']
    if debug:
        print()
        print('----df consumos:')
        print(df_fraudes_completo.head(2))
        print('----instalaciones totales etiquetadas:')
        print(df_fraudes_completo.instalacion.nunique())
        print()
        print('----df fraudes:')
        print(df_fraudes[cols].head(2))
        print()
        print('----valores is_fraud:')
        print(df_fraudes.is_fraud.value_counts())
        print()
        print('----fecha máxima de consumo y mínima de fraudes:')
        print(df_fraudes_completo.date.max())
        print(df_fraudes.query('is_fraud == 1').date.min())
        print()
        print('----is_fraud=1 en df_fraudes:')
        print(df_fraudes.query('is_fraud == 1')[['instalacion','mesmulta']][0:20])
    df_fraudes_completo_etiquetado = df_fraudes_completo.merge(df_fraudes[cols], how = 'left', 
                left_on = ['instalacion','mesfac'], right_on = ['instalacion','mesmulta'], indicator = True)
    if debug:
        print()
        print('----valores merge:')
        print(df_fraudes_completo_etiquetado._merge.value_counts())
        print()
        print('----both valores is_fraud:')
        print(df_fraudes_completo_etiquetado.query('_merge == "both"').is_fraud.value_counts())
    # PARA DUPLICADOS: SI ALGUN REGISTRO TIENE MULTA USO EL ULTIMO CON MULTA
    df_fraudes_completo_etiquetado.sort_values(by='is_fraud', ascending=True, inplace=True)
    df_fraudes_completo_etiquetado.drop_duplicates(subset=['instalacion','mesfac'], keep='last', inplace=True)

    df_fraudes_completo_etiquetado.drop(columns=['mesmulta','_merge'])

    if debug:
        print(f'columnas df_fraudes_completo_etiquetado: {df_fraudes_completo_etiquetado.columns.tolist()}')
        print(f'----Prop de fraude:{df_fraudes_completo_etiquetado.is_fraud.value_counts()}')
        print(f'----Prop de fraude:{df_fraudes_completo_etiquetado.is_fraud.value_counts(normalize=True)}')
        print(df_fraudes_completo_etiquetado.head(5))
    print(f'Tamaño final df datos históricos completos etiquetados: {df_fraudes_completo_etiquetado.shape}')
    print(f'Intervalo de fechas: {df_fraudes_completo_etiquetado.date.min()} {df_fraudes_completo_etiquetado.date.max()}')
    print(f'Proporción de fraude:{df_fraudes_completo_etiquetado.is_fraud.value_counts(normalize=True)}')
    print('---Finalizado: Generación de datos de consumo etiquetados---')
    if save:
        df_fraudes_completo_etiquetado.to_parquet(nombre_path_historico_datos_completos_etiquetados)
    return df_fraudes_completo_etiquetado

def series_de_consumo_etiquetadas(df_fraudes_completo_etiquetado = None, debug = False, save = True, min_cant_regs = 6, meses_atras = 0):
    '''
    min_cant_regs: Mínimo de registros de consumo asociados a una serie para que sea incluida
    meses_atras: Meses desde el último consumo etiquetado registrado para tener en cuenta. Para evitar incluir registros viejos y hacer muy grande el dataset.
    '''
    print('---Generación de series de consumo etiquetadas---')
    #Añadimos 12 meses a la mínima fecha de consumo para que puedan computarse series de 12 consumos completas
    if df_fraudes_completo_etiquetado is None:
        df_fraudes_completo_etiquetado = pd.read_parquet(nombre_path_historico_datos_completos_etiquetados)

    # Quitamos filas de instalaciones con fórmula, según parámetro
    if quitar_instalaciones_con_formula:
        print('Quitando instalaciones con fórmula de los datos de entrenamiento...')
        instalaciones_con_formula = (
            df_fraudes_completo_etiquetado.loc[
                df_fraudes_completo_etiquetado['con_formula'].astype('string').str.strip().eq('1'),
                'instalacion'
            ]
            .unique()
        )
        df_fraudes_completo_etiquetado = df_fraudes_completo_etiquetado[
            ~df_fraudes_completo_etiquetado['instalacion'].isin(instalaciones_con_formula)
        ].copy()

    if meses_atras == 0:
        fecha_minima_serie = df_fraudes_completo_etiquetado.date.min()+pd.DateOffset(months=12)
    else:
        fecha_minima_serie = df_fraudes_completo_etiquetado.date.max()-pd.DateOffset(months=meses_atras)
        print(f'Incluyendo series desde {meses_atras} meses antes del último consumo. Fecha mínima: {fecha_minima_serie}')
    # Cambiamos el nombre de la columna actividad a categoria para compatibilidad
    df_fraudes_completo_etiquetado['categoria'] = df_fraudes_completo_etiquetado['actividad']
    #Tabla fraudes
    fecha_fraud_list = df_fraudes_completo_etiquetado[(df_fraudes_completo_etiquetado['is_fraud']==1)&(df_fraudes_completo_etiquetado.date>= fecha_minima_serie)]['date'].astype(str).unique().tolist()
    if debug:
        print(f'----fecha mínima serie:{fecha_minima_serie}')
        print(f'----dimensiones datos etiquetados:{df_fraudes_completo_etiquetado.shape}')
        print(f'----columnas datos etiquetados:{df_fraudes_completo_etiquetado.columns.tolist()}')
        print(f'----tipos datos etiquetados:{df_fraudes_completo_etiquetado.dtypes}')
        print(f'----nulos datos etiquetados:{df_fraudes_completo_etiquetado.isnull().sum()}')
        print(f'----unicos datos etiquetados:{df_fraudes_completo_etiquetado.nunique()}')
        print('-----------------------------------------------------')
        print(f'----Fechas de fraudes:{fecha_fraud_list}')
    list_df = []
    for fecha_fraud in tqdm(fecha_fraud_list, total=len(fecha_fraud_list)):
        df_etiquetado = df_fraudes_completo_etiquetado[df_fraudes_completo_etiquetado.date<=fecha_fraud].copy()
        ctas_series = df_etiquetado[df_etiquetado.date==fecha_fraud].instalacion.unique().tolist()
        df_etiquetado = df_etiquetado[df_etiquetado.instalacion.isin(ctas_series)]
        date_inicial = str(pd.to_datetime(fecha_fraud)- pd.DateOffset(months = 12))
        df_etiquetado = df_etiquetado[df_etiquetado['date']>=date_inicial]
        if debug:
            print(f'++ #### df_etiquetado ({fecha_fraud}): {df_etiquetado.shape}')
            print(f'++--------is_fraud date>={date_inicial}: {df_etiquetado.is_fraud.value_counts()}')
        # Obtenemos datos categóricos para la serie anterior al fraude, sin incluirlo
        df_previo = df_etiquetado[ df_etiquetado['date']<fecha_fraud ].groupby(['instalacion'])
        if debug:
            df_previo_aux = df_etiquetado[ df_etiquetado['date']<fecha_fraud ]
            print(f'++--------fecha_fraud: {fecha_fraud}, fechas df_previo: {df_previo_aux.date.min()} - {df_previo_aux.date.max()}')
            print(f'++--------fechas df_previo unicas: {df_previo_aux.date.unique().tolist()}')
        # Conteo de registros
        if debug:
            print('Conteos de registros y categorías...')
        df_cant_regs = df_previo.size().reset_index(name='cant_regs')
        # Procesamiento de categorías
        df_categoria = df_previo.categoria.apply(list).reset_index()
        df_categoria["cant_categorias"] = df_categoria.apply(lambda x: len(list(set(x["categoria"]))) if isinstance(x["categoria"],list) else 0,axis=1)
        df_categoria["ult_categoria"] = df_categoria.apply(lambda x: x["categoria"][-1],axis=1)
        def cat_mas_freq(row):
            serie = pd.Series(row["categoria"])
            if not serie.value_counts().empty:
                return serie.value_counts().idxmax()
            else:
                return ''
        df_categoria["categ_mas_frecuente"] = df_categoria.apply(cat_mas_freq,axis=1)
        def cambios_categ(row):
            serie = pd.Series(row["categoria"])
            if not serie.value_counts().empty:
                return serie.ne(serie.shift().bfill()).astype(int).sum()
            else:
                return 0
        df_categoria["cambios_categoria"] = df_categoria.apply(cambios_categ,axis=1)

        # Otros valores categóricos de las series
        if debug:
            print('Otros valores categóricos...')
        df_actividad = df_previo.actividad.apply(list).reset_index()
        df_actividad["actividad"] = df_actividad.apply(lambda x: x["actividad"][-1],axis=1)
        df_localidad = df_previo.localidad.apply(list).reset_index()
        df_localidad["localidad"] = df_localidad.apply(lambda x: x["localidad"][-1],axis=1)
        df_estado = df_previo.estado.apply(list).reset_index()
        df_estado["estado"] = df_estado.apply(lambda x: x["estado"][-1],axis=1)
        df_tipo_servicio = df_previo.tipo_servicio.apply(list).reset_index()
        df_tipo_servicio["tipo_servicio"] = df_tipo_servicio.apply(lambda x: x["tipo_servicio"][-1],axis=1)
        df_tipo_calculo = df_previo.tipo_calculo.apply(list).reset_index()
        df_tipo_calculo["tipo_calculo"] = df_tipo_calculo.apply(lambda x: x["tipo_calculo"][-1],axis=1)
        df_con_formula = df_previo.con_formula.apply(list).reset_index()
        df_con_formula["con_formula"] = df_con_formula.apply(lambda x: x["con_formula"][-1],axis=1)
        df_cant_conex = df_previo.cant_conex.apply(list).reset_index()
        df_cant_conex["cant_conex"] = df_cant_conex.apply(lambda x: x["cant_conex"][-1],axis=1)
        df_porcentaje = df_previo.porcentaje.apply(list).reset_index()
        df_porcentaje["porcentaje"] = df_porcentaje.apply(lambda x: x["porcentaje"][-1],axis=1)

        # Asignamos variable objetivo desde el df etiquetado original para la fecha de insp (fecha_fraud)
        df_target = df_etiquetado[ df_etiquetado['date']==fecha_fraud ][['instalacion','is_fraud']]

        # Pivoteo y merge de valores
        if debug:
            print('Armado de las series y merge de datos...')
        cols_ant = [str(x)+'_anterior' for x in range(12,-1,-1)]
        df_etiquetado = df_etiquetado.pivot_table(index=['instalacion'], columns=['date'] , values='consumo_medido')
        if debug:
            print(f'++ #### Dimensiones df_etiquetado pivotado: {df_etiquetado.shape}')
        df_etiquetado.columns = cols_ant
        df_etiquetado['date_fiscalizacion'] = fecha_fraud
        df_etiquetado.reset_index(inplace=True)
        df_etiquetado['mes']=mes=int(fecha_fraud[5:7])
        df_etiquetado['bimestre']=(mes-1)//2+1
        df_etiquetado['trimestre']=(mes-1)//3+1
        df_etiquetado['cuatrimestre']=(mes-1)//4+1
        df_etiquetado['semestre']=(mes-1)//6+1
        df_etiquetado = df_etiquetado.merge(df_cant_regs, on='instalacion', how='left')
        df_etiquetado = df_etiquetado.merge(df_categoria.drop(columns=['categoria']), on='instalacion', how='left')
        df_etiquetado = df_etiquetado.merge(df_actividad, on='instalacion', how='left')
        df_etiquetado = df_etiquetado.merge(df_localidad, on='instalacion', how='left')
        df_etiquetado = df_etiquetado.merge(df_estado, on='instalacion', how='left')
        df_etiquetado = df_etiquetado.merge(df_tipo_servicio, on='instalacion', how='left')
        df_etiquetado = df_etiquetado.merge(df_tipo_calculo, on='instalacion', how='left')
        df_etiquetado = df_etiquetado.merge(df_con_formula, on='instalacion', how='left')
        df_etiquetado = df_etiquetado.merge(df_cant_conex, on='instalacion', how='left')
        df_etiquetado = df_etiquetado.merge(df_porcentaje, on='instalacion', how='left')
        df_etiquetado = df_etiquetado.merge(df_target, on='instalacion', how='left')
        # Quitamos filas con is_fraud nulo
        df_etiquetado = df_etiquetado.dropna(subset=['is_fraud'])
        if debug:
            print(f'++ #### Dimensiones df_etiquetado pivotado luego de merges: {df_etiquetado.shape}')
        list_df.append(df_etiquetado)
        if debug:
            print(f'----Fecha:{fecha_fraud}')
            print(f'----dimensiones df_etiquetado:{df_etiquetado.shape}')
            print(f'----valores is_fraud df_etiquetado:{df_etiquetado.is_fraud.value_counts()}')
            print(f'----proporcion fraude df_etiquetado:{df_etiquetado[df_etiquetado.is_fraud==1].shape[0]/df_etiquetado.shape[0]}')
            print(f'df_target: {df_target.head(2)}, {df_target.is_fraud.value_counts()}')
    df_wide = pd.concat(list_df)
    # Filtramos series con menos de 6 registros de consumo, antes del join con normales:
    df_wide.query(f'cant_regs >= {min_cant_regs}', inplace=True)

    # Filtrar: 
    # - Mantener todos los registros positivos
    # - Mantener solo los negativos de instalaciones que NO tienen ningún positivo
    instalaciones_con_fraude = df_wide.loc[df_wide['is_fraud'] == 1, 'instalacion'].unique()
    df_wide = df_wide[
        (df_wide['is_fraud'] == 1) |
        (~df_wide['instalacion'].isin(instalaciones_con_fraude))
    ]

    #Otros filtros
    df_wide['id'] = list(range(len(df_wide)))

    if save:
        df_wide.to_parquet(nombre_path_historico_series_etiquetadas)
    if debug:
        print('-----------------------------------------------------')
        print(f'----Totales de clase positiva: {df_wide["is_fraud"].value_counts()}')
        print(f'----Proporción de clase positiva: {df_wide["is_fraud"].value_counts(normalize=True)}')
        print(f'----Nombres de columnas df_wide: {df_wide.columns.tolist()}')
        print('-----------------------------------------------------')
    print(f'Tamaño final series etiquetadas: {df_wide.shape}')
    print(f'Proporción de clase positiva: {df_wide["is_fraud"].value_counts(normalize=True)}')
    print(f'Fechas de fiscalización: {df_wide.date_fiscalizacion.min()} - {df_wide.date_fiscalizacion.max()}')
    print('---Finalizado: Generación de series de consumo etiquetadas---')
    return df_wide

def cleaning_feature_engineering(df_wide_completo = None, debug = False, save = True):
    print('---Generación de features de series de consumo etiquetadas---')
    if df_wide_completo is None:
        df_wide_completo = pd.read_parquet(nombre_path_historico_series_etiquetadas)
    #PREGUNTAMOS SI EXISTE HISTORICO, PARA NO RECALCULAR FEATURES YA COMPUTADAS
    if os.path.exists(nombre_path_historico_series_features):
        #QUITAMOS SERIES EXISTENTES DE DF_WIDE_COMPLETO
        df_series_features_existentes = pd.read_parquet(nombre_path_historico_series_features)
        print(f'-- Usando datos históricos de feature eng: {df_series_features_existentes.shape} {nombre_path_historico_series_features}')
        df_series_features_existentes = df_series_features_existentes[['instalacion','date_fiscalizacion']]
        df_wide_completo = df_series_features_existentes.merge(df_wide_completo, on=['instalacion','date_fiscalizacion'],how='outer',indicator=True)
        df_wide_completo = df_wide_completo.query('_merge=="right_only"').drop(columns=['_merge'])
        #print(f'dimensiones luego de preprocesar historico: {df_wide_completo.shape}')

    df = df_wide_completo.rename(columns={'is_fraud':'target','id':'index'})
    print(f'Tamaño datos wide a agregar (nuevos datos no catalogados antes): {df.shape}')
    variables_consumo = [x for x in df.columns if '_anterior' in x and x!='0_anterior']#sin 0_anterior (cons actual)#
    df.loc[:,['index']+variables_consumo] = llenar_val_vacios_ciclo(df.loc[:,['index']+variables_consumo], 12)
    df.loc[:,['index']+variables_consumo] = df.loc[:,['index']+variables_consumo].fillna(0)
    pipe_feature_engeniering_consumo = Pipeline(
        [
            ("tsfel vars", TsfelVars(features_names_path=None,num_periodos= 12)),
            ("add vars3",  ExtraVars(num_periodos=3)),
            ("add vars6",  ExtraVars(num_periodos=6)),
            ("add vars12", ExtraVars(num_periodos=12)),
        ]
            )
    # CARGAMOS HISTÓRICO SI EXISTE
    if os.path.exists(nombre_path_historico_series_features):
        df_series_features_existentes = pd.read_parquet(nombre_path_historico_series_features)
    else:
        df_series_features_existentes = pd.DataFrame()
    # SI HAY NUEVOS REGS SIN FEATURES CALCULAR, SINO ASIGNAR VACÍO
    if df.shape[0] > 0:
        df_features = pipe_feature_engeniering_consumo.fit_transform(
            df[['index']+variables_consumo])
        cols_fs = ['index']+df_features.columns.tolist()[13:]
        df_completo = df.merge(df_features[cols_fs], how='inner', on=['index'], indicator=False)
    else:
        df_completo = pd.DataFrame()
    guardar = True # CONTROL PARA SABER SI HAY QUE ACTUALIZAR ARCHIVO
    if len(df_series_features_existentes) > 0:
        if len(df_completo) > 0:
            df_completo = pd.concat([df_series_features_existentes, df_completo])
        else:
            guardar = False
            df_completo = df_series_features_existentes
    elif len(df_completo) == 0:
        guardar = False
    if guardar & save:
        df_completo.to_parquet(nombre_path_historico_series_features)
    print(f'Tamaño final series con features: {df_completo.shape}')
    print(f'Proporción de positivos: {df_completo.target.value_counts(normalize=True)}')
    if debug:
        print('-----------------------------------------------------')
        print(f'----columnas df_completo: {df_completo.columns.tolist()}')
        print(f'----tipos df_completo: {df_completo.dtypes}')
        print(f'----nulos df_completo: {df_completo.isnull().sum()}')
        print(f'----unicos df_completo: {df_completo.nunique()}')
        print('-----------------------------------------------------')
    print('---Finalizado: Generación de features de series de consumo etiquetadas---')
    return df_completo

def feature_selection_dataset_entrenamiento(df = None, debug=False):
    if df is None:
        df = pd.read_parquet(nombre_path_historico_series_features)
    print('---Selección de Features y Armado de Dataset de Entrenamiento---')
    X = df.drop('target', axis=1)
    y = df['target']
    print(f'Tamaño original X: {X.shape}, Tamaño original y: {y.shape}')
    variables_consumo = [x for x in X.columns if '_anterior' in x]# and x!='0_anterior'
    cols_excluir = ['index', 'instalacion', 'date_fiscalizacion'] + variables_consumo + variables_categoricas_train
    cols_for_feature_sel = [x for x in X.columns if x not in cols_excluir]
    select_by_constant = feature_selection_by_constant(X, y, cols_for_feature_sel, th=0.99)
    select_by_boruta = feature_selection_by_boruta(X[select_by_constant].fillna(0), y, N=5)
    print(f" # variables seleccionadas por Boruta : {len(select_by_boruta)}")
    feat_selec = pd.DataFrame({'constant':[select_by_constant],'boruta':[select_by_boruta]})
    feat_selec.to_parquet(nombre_path_historico_features_selected)
    X.to_parquet(nombre_path_historico_X)
    y_guardar = pd.DataFrame(y)
    y_guardar.to_parquet(nombre_path_historico_Y)
    print(f'Tamaño final X: {X.shape}, Tamaño y: {y.shape}, Proporción de positivos: {y.value_counts(normalize=True)}')
    print(f'---Finalizado: Selección de Features y Armado de Dataset de Entrenamiento---')
    return X, y, feat_selec

## PARA POC (INFERENCIA)

def series_de_consumo_mes_especifico(df_consumo=None,mes=False,debug=False,min_cant_regs=6, save=True):
    if df_consumo is None:
        df_consumo = pd.read_parquet(nombre_path_historico)
    if debug:
        print(f'Shape consumos antes de drop_duplicates: {df_consumo.shape}')
    df_consumo.drop_duplicates(subset=['instalacion','mesfac'],inplace=True)
    if debug:
        print(f'Shape consumos despues de drop_duplicates: {df_consumo.shape}')
    mes = df_consumo.date.max().strftime("%Y/%m") if not mes else mes
    print(f'---Generación de series de consumo para predicción de mes específico: {mes}---')
    mensajeError = 'Ingrese un mes correcto: El formato es AÑO/MES, separados por /, por ejemplo 2022/12'
    assert len(mes.split("/"))==2, mensajeError
    assert mes.split("/")[0].isnumeric() & mes.split("/")[1].isnumeric(), mensajeError
    # FILTRAR CONSUMOS DE LAS FECHAS DENTRO DEL INTERVALO E INSTALACIONES DEL PERÍODO
    print('Filtrado de datos del período')
    mesDate = datetime.strptime(mes, '%Y/%m')
    mesInicialDate = mesDate - pd.DateOffset(months = 11)
    print(f'Mes Inicial Series: {mesInicialDate}')
    if debug:
        print(f'----mesDate: {mesDate}')
        print(f'----mesInicialDate: {mesInicialDate}')
        print(f'----dimensiones datos consumo:{df_consumo.shape}')
        print(f'----columnas datos consumo:{df_consumo.columns.tolist()}')
        print('-----------------------------------------------------')
    df_filtrado = df_consumo[ (df_consumo['date'] >= mesInicialDate) & (df_consumo['date'] <= mesDate) ]
    ctas_mes = df_filtrado[ df_filtrado.date==mesDate ].instalacion.unique().tolist()
    df_filtrado = df_filtrado[df_filtrado.instalacion.isin(ctas_mes)]
    df_filtrado['categoria'] = df_filtrado['actividad']
    if debug:
        print(f'----dimensiones datos consumo filtrados:{df_filtrado.shape}')
        print(f'----fechas datos consumo filtrados:{df_filtrado.date.min()} - {df_filtrado.date.max()}')
        print(f'----número de instalaciones:{df_filtrado.instalacion.nunique()}')
        print('-----------------------------------------------------')
    print('Consumos registrados: Contabilizando cantidad de registros por instalación')
    df_previo = df_filtrado.groupby(['instalacion'])
    df_cant_regs = df_previo.size().reset_index(name='cant_regs')
    print('Categorías: Contabilizando categorías del período y última categoría por instalación')
    df_categoria = df_previo.categoria.apply(list).reset_index()
    df_categoria["cant_categorias"] = df_categoria.apply(lambda x: len(list(set(x["categoria"]))) if isinstance(x["categoria"],list) else 0,axis=1)
    df_categoria["ult_categoria"] = df_categoria.apply(lambda x: x["categoria"][-1],axis=1)
    print('Categorías: Identificando categorias mas frecuentes del período por instalación')
    def cat_mas_freq(row):
        serie = pd.Series(row["categoria"])
        if not serie.value_counts().empty:
            return serie.value_counts().idxmax()
        else:
            return ''
    df_categoria["categ_mas_frecuente"] = df_categoria.apply(cat_mas_freq,axis=1)
    print('Categorías: Contabilizando cambios')
    def cambios_categ(row):
        serie = pd.Series(row["categoria"])
        if not serie.value_counts().empty:
            return serie.ne(serie.shift().bfill()).astype(int).sum()
        else:
            return 0
    df_categoria["cambios_categoria"] = df_categoria.apply(cambios_categ,axis=1)

    print('Otros valores categóricos de las series')
    # Otros valores categóricos de las series
    df_actividad = df_previo.actividad.apply(list).reset_index()
    df_actividad["actividad"] = df_actividad.apply(lambda x: x["actividad"][-1],axis=1)
    df_localidad = df_previo.localidad.apply(list).reset_index()
    df_localidad["localidad"] = df_localidad.apply(lambda x: x["localidad"][-1],axis=1)
    df_estado = df_previo.estado.apply(list).reset_index()
    df_estado["estado"] = df_estado.apply(lambda x: x["estado"][-1],axis=1)
    df_tipo_servicio = df_previo.tipo_servicio.apply(list).reset_index()
    df_tipo_servicio["tipo_servicio"] = df_tipo_servicio.apply(lambda x: x["tipo_servicio"][-1],axis=1)
    df_tipo_calculo = df_previo.tipo_calculo.apply(list).reset_index()
    df_tipo_calculo["tipo_calculo"] = df_tipo_calculo.apply(lambda x: x["tipo_calculo"][-1],axis=1)
    df_con_formula = df_previo.con_formula.apply(list).reset_index()
    df_con_formula["con_formula"] = df_con_formula.apply(lambda x: x["con_formula"][-1],axis=1)
    df_cant_conex = df_previo.cant_conex.apply(list).reset_index()
    df_cant_conex["cant_conex"] = df_cant_conex.apply(lambda x: x["cant_conex"][-1],axis=1)
    df_porcentaje = df_previo.porcentaje.apply(list).reset_index()
    df_porcentaje["porcentaje"] = df_porcentaje.apply(lambda x: x["porcentaje"][-1],axis=1)
    print('Iniciando armado de series')
    cols_ant = [str(x)+'_anterior' for x in range(12,0,-1)]
    
    df_series_final = df_filtrado.pivot_table(index=['instalacion'], columns=['date'] , values='consumo_medido')
    print('Iniciando unión de series y características')
    df_series_final.columns = cols_ant
    #df_series_final['date_fiscalizacion'] = fecha_fraud
    df_series_final.reset_index(inplace=True)
    df_series_final['mes']=mesSerie=int(mes[5:7])
    df_series_final['bimestre']=(mesSerie-1)//2+1
    df_series_final['trimestre']=(mesSerie-1)//3+1
    df_series_final['cuatrimestre']=(mesSerie-1)//4+1
    df_series_final['semestre']=(mesSerie-1)//6+1
    df_series_final = df_series_final.merge(df_cant_regs, on='instalacion', how='left')
    df_categoria.rename(columns={'categoria':'lista_categorias'}, inplace=True)
    df_series_final = df_series_final.merge(df_categoria, on='instalacion')

    df_series_final = df_series_final.merge(df_actividad, on='instalacion', how='left')
    df_series_final = df_series_final.merge(df_localidad, on='instalacion', how='left')
    df_series_final = df_series_final.merge(df_estado, on='instalacion', how='left')
    df_series_final = df_series_final.merge(df_tipo_servicio, on='instalacion', how='left')
    df_series_final = df_series_final.merge(df_tipo_calculo, on='instalacion', how='left')
    df_series_final = df_series_final.merge(df_con_formula, on='instalacion', how='left')
    df_series_final = df_series_final.merge(df_cant_conex, on='instalacion', how='left')
    df_series_final = df_series_final.merge(df_porcentaje, on='instalacion', how='left')
    
    #AGREGAMOS MES
    df_series_final['mesfac'] = mes

    # Filtramos series con menos de min_cant_regs registros de consumo:
    print(f'Filtramos series con menos de {min_cant_regs} registros de consumo: Dimensiones anteriores: {df_series_final.shape}')
    df_series_final.query(f'cant_regs >= {min_cant_regs}', inplace=True)
    #print(f'Dimensiones Luego de filtrar: {df_series_final.shape}')

    if debug:
        print('-----------------------------------------------------')
        print(f'----dimensiones series finales:{df_series_final.shape}')
        print(f'----Columnas series finales:{df_series_final.columns.tolist()}')
        print('-----------------------------------------------------')
    
    if save:
        df_series_final.to_parquet(nombre_path_historico_series_mes)
    print('----Finalizado armado de series del mes----')
    return df_series_final

def cleaning_feature_engineering_mes_especifico(df_series_mes=None,num_bloques=30, debug=False):
    print('---Generación de features de series de consumo de mes específico---')
    if df_series_mes is None:
        df_series_mes = pd.read_parquet(nombre_path_historico_series_mes)
    variables_consumo = [x for x in df_series_mes.columns if '_anterior' in x]
    df_series_mes.loc[:,variables_consumo] = llenar_val_vacios_ciclo(df_series_mes.loc[:,variables_consumo], 12)
    df_series_mes.loc[:,variables_consumo] = df_series_mes.loc[:,variables_consumo].fillna(0)
    df_series_mes['index'] = list(range(len(df_series_mes)))
    pipe_feature_engeniering_consumo = Pipeline(
        [
            ("tsfel vars", TsfelVars(features_names_path=None,num_periodos= 12)),
            ("add vars3",  ExtraVars(num_periodos=3)),
            ("add vars6",  ExtraVars(num_periodos=6)),
            ("add vars12", ExtraVars(num_periodos=12)),
        ]
            )
    
    batch_size = len(df_series_mes) // num_bloques
    
    # Ver si existe archivo incremental de ejecuciones previas fallidas
    if os.path.exists(nombre_path_historico_series_features_mes_parcial):
        # Determinar último batch procesado
        table = pd.read_parquet(nombre_path_historico_series_features_mes_parcial)
        first_batch = len(table) // batch_size
        print(f'Continuamos desde batch {first_batch}...')
    else:
        # Iniciamos desde el principio el procesamiento si no existe archivo parcial
        print('Iniciando proceso de extracción de features desde el principio...')
        table = pd.DataFrame()
        first_batch = 0
    for i in range(first_batch, num_bloques):
        start_idx = i * batch_size
        end_idx = (i + 1) * batch_size if i < num_bloques - 1 else len(df_series_mes)

        batch_data = df_series_mes.iloc[start_idx:end_idx]
        processed_data = pipe_feature_engeniering_consumo.fit_transform(batch_data[['index']+variables_consumo])
        cols_fs = ['index']+processed_data.columns.tolist()[len(variables_consumo)+1:]
        df_completo = batch_data.merge(processed_data[cols_fs], how='inner', on=['index'], indicator=False)

        # Write the processed data to the Parquet file
        if i == 0:
            table = df_completo.copy()
        else:
            table = pd.read_parquet(nombre_path_historico_series_features_mes_parcial)
            #os.rename(nombre_path_historico_series_features_mes_parcial, nombre_path_historico_series_features_mes_parcial+'2')
            table = pd.concat([table,df_completo])
            table['index'] = list(range(len(table)))
        table.to_parquet(nombre_path_historico_series_features_mes_parcial)
        df_completo_final = table
        print(f'Batch {i} procesado y agregado a {nombre_path_historico_series_features_mes_parcial}. Dimensiones: {table.shape}')
    
    # Renombramos el archivo parcial a final al completar el proceso
    if os.path.exists(nombre_path_historico_series_features_mes):
        if os.path.exists(nombre_path_historico_series_features_mes_anterior):
            os.remove(nombre_path_historico_series_features_mes_anterior)
            time.sleep(5)
        os.rename(nombre_path_historico_series_features_mes, nombre_path_historico_series_features_mes_anterior)
        time.sleep(5)
    os.rename(nombre_path_historico_series_features_mes_parcial, nombre_path_historico_series_features_mes)
    print(f'Dimensiones finales del dataset de features para el mes: {df_completo_final.shape}')
    print('---Finalizado: Generación de features de series de consumo etiquetadas mes específico---')
    return df_completo_final