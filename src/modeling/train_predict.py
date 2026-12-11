import sys
from datetime import date
import pandas as pd
import numpy as np
import os
import joblib
from tqdm import tqdm
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from src.preprocessing.preprocessing  import llenar_val_vacios_str,llenar_val_vacios_ciclo,TsfelVars, ExtraVars,ToDummy, TeEncoder, CardinalityReducer
from src.modeling.feature_selection import feature_selection_by_constant, feature_selection_by_boruta, feature_selection_by_correlation
from src.modeling.supervised_models import LGBMModel
module_path = os.path.abspath(os.path.join('../../'))
if module_path not in sys.path:
    sys.path.append(module_path)

nombre_carpeta_datos = '../../data'
nombre_carpeta_reportes = '../../reports'
nombre_path_historico_features_selected = nombre_carpeta_datos+'/historico/features_selected.parquet'
nombre_path_historico_X = nombre_carpeta_datos+'/historico/X.parquet'
nombre_path_historico_Y = nombre_carpeta_datos+'/historico/Y.parquet'
nombre_path_historico_modelo_LGBM = nombre_carpeta_datos+'/historico/modelo_lgbm.pkl'
nombre_path_historico_series_features_mes = nombre_carpeta_datos+'/historico/df_series_features_mes.parquet'
nombre_path_historico_predicciones_ultimo_mes = nombre_carpeta_datos+'/historico/df_predicciones_ultimo_mes.parquet'
nombre_path_historico_predicciones_ultimo_mes_excel = nombre_carpeta_reportes+f'/reporte_predicciones_{date.today()}.xlsx'
nombre_path_historico_instalacion_cuenta = nombre_carpeta_datos+'/historico/df_instalacion_cuenta.parquet'

# Variables categóricas a utilizar en el modelo
variables_categoricas_train = ['mes','cant_categorias', 'ult_categoria', 'categ_mas_frecuente', 'cambios_categoria',
                    'localidad','estado','tipo_servicio','tipo_calculo','con_formula', 'cant_conex','porcentaje']
                    # 'bimestre', 'trimestre', 'cuatrimestre', 'semestre','actividad']

def train_lgbm_model(vars_categ = None,prop_datos_train=1,test_size=0.2,random_state=None,debug=False,param_imb_method='over'):
    '''
    prop_datos_train: Proporción de datos a usar, tomando muestras mensuales para cada mes, para evitar sobrecarga de memoria
    '''
    print('---Entrenamiento modelo LGBM sobre Dataset---')
    if vars_categ is not None:
        variables_categoricas = vars_categ
    else:
        variables_categoricas = variables_categoricas_train
    X_original = pd.read_parquet(nombre_path_historico_X)
    y_aux_original = pd.read_parquet(nombre_path_historico_Y)
    if debug:
        print(f'X shape: {X_original.shape}, prop target: {y_aux_original.target.mean()}')
    # Si viene parametro de proporcion de dataset, filtramos por mes y target manteniendo esa proporción aleatoria
    if prop_datos_train<1:
        X_original['target'] = y_aux_original['target']
        if debug:
            conteo_grupos = X_original.groupby(['date_fiscalizacion'], group_keys=False)\
                .agg({'target':['count','mean']})
            print(f'Filas por mes y target: {conteo_grupos}')
        filtered_X = pd.DataFrame()
        for _, grupo in X_original.groupby('date_fiscalizacion'):
            muestra = grupo.groupby('target', group_keys=False).apply(
                lambda x: x.sample(frac=prop_datos_train,random_state=random_state)
            )
            filtered_X = pd.concat([filtered_X, muestra], ignore_index=True)
        if debug:
            print(f'X Filtrado shape: {filtered_X.shape}, prop target: {filtered_X.target.mean()}')
            conteo_grupos = filtered_X.groupby(['date_fiscalizacion'], group_keys=False)\
                .agg({'target':['count','mean']})
            print(f'Filas por mes y target: {conteo_grupos}')
        X = filtered_X.drop(columns=['target'])
        y = filtered_X['target']
    else:
        X = X_original
        y = y_aux_original['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    if debug:
        print(f'X train shape: {X_train.shape}, prop target: {y_train.mean()}')
        print(f'X test shape: {X_test.shape}, prop target: {y_test.mean()}')
    feat_selec = pd.read_parquet(nombre_path_historico_features_selected)
    feautures_selected = select_by_boruta = feat_selec['boruta'][0].tolist()
    variables_consumo = [x for x in X.columns if '_anterior' in x]# and x!='0_anterior'
    cols_for_model = variables_categoricas+variables_consumo[:-1]+feautures_selected
    # Definimos el metodo de balanceo de clases con su correspondiente umbral y el pipeline de pre-procesamiento de variables categoricas.
    # param_imb_method = 'over'#under Viene por parámetro
    sam_th = 1#1
    periodo = 12
    preprocesor = 1 # Pipeline de variables categoricas
    train_lgbm_model = LGBMModel(cols_for_model,
                             hyperparams=None,
                             search_hip=True,
                             sampling_th = sam_th,
                             preprocesor_num = preprocesor,
                             sampling_method=param_imb_method,
                             vars_categoricas=variables_categoricas)
    if debug:
        print('Iniciando Entrenamiento')
    lgbm_model = train_lgbm_model.train(X_train,y_train,X_test, y_test)
    joblib.dump(lgbm_model, nombre_path_historico_modelo_LGBM)
    print(f'Dimensiones X: {X.shape}, Dimensiones y: {y.shape}')
    print('---Finalizado: Entrenamiento modelo LGBM sobre Dataset---')
    return X_train, X_test, y_train, y_test, cols_for_model, lgbm_model

def predicciones_mes(vars_categ = None, series_features_mes = None, umbral_fraude = 0.90, num_resultados = 50000, debug=False):
    if series_features_mes is None:
        series_features_mes = pd.read_parquet(nombre_path_historico_series_features_mes)
    if vars_categ is not None:
        variables_categoricas = vars_categ
    else:
        variables_categoricas = variables_categoricas_train
    variables_consumo = [x for x in series_features_mes.columns if '_anterior' in x]
    features_selected = pd.read_parquet(nombre_path_historico_features_selected)
    features_selected = features_selected['boruta'].tolist()[0].tolist()
    cols_for_model = variables_categoricas+variables_consumo+features_selected
    #cols_for_model = [col for col in cols_for_model if col in series_features_mes.columns]
    print('Iniciando carga de modelo y predicción de valores')
    lgbm_model = joblib.load(nombre_path_historico_modelo_LGBM)
    predicciones = lgbm_model.predict_proba(series_features_mes[cols_for_model])[:,1]
    series_features_mes['indice_riesgo'] = predicciones
    
    print('Ordenando listado por índice de riesgo')
    series_features_mes.sort_values('indice_riesgo',ascending=False,inplace=True)
    series_features_mes.to_parquet(nombre_path_historico_predicciones_ultimo_mes)
    cols_export = ['instalacion'] + variables_categoricas + variables_consumo + ['indice_riesgo']
    # Filtramos el reporte por umbral de índice de riesgo o por total de instalaciones
    #series_excel = series_features_mes.query(f'indice_riesgo>{umbral_fraude}')
    series_excel = series_features_mes[:num_resultados]
    series_excel[cols_export].to_excel(nombre_path_historico_predicciones_ultimo_mes_excel)
    print('--- Finalizada la predicción de índice de riesgo de fraude para el mes ---')
    return series_features_mes