"""Entrena y exporta el bundle que consume la app de Streamlit del TF1."""
import json
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.datos import cargar_datos
from src.ingenieria import ClusteringSubmercado, GeneradorCaracteristicasInmobiliarias
from src.metricas import evaluar
from src.preparacion import preparar_base_actual
from src.persistencia import LightGBMSerializado
from src.validacion import construir_entrega, separar_xy


def main():
    print("Preparando la partición temporal y el conjunto de entrenamiento...")
    base = preparar_base_actual(cargar_datos(), conservar_id=True)
    entrega = construir_entrega(base)
    train_final = entrega.loc[
        entrega.particion.ne("prueba") & entrega.incluido_iqr_final.fillna(False)
    ].copy()
    test_final = entrega.loc[
        entrega.particion.eq("prueba") & entrega.incluido_iqr_final.fillna(False)
    ].copy()
    X_train, y_train_usd = separar_xy(train_final)
    X_test, y_test_usd = separar_xy(test_final)

    print(f"Train final: {len(train_final):,} filas | Test ciego: {len(test_final):,} filas")
    clusterer = ClusteringSubmercado(n_clusters=4, random_state=42)
    clusterer.fit(X_train, y_train_usd)

    generador_features = GeneradorCaracteristicasInmobiliarias().fit(X_train)
    X_train_eng = generador_features.transform(clusterer.transform(X_train))
    X_test_eng = generador_features.transform(clusterer.transform(X_test))

    columnas_numericas = [
        "superficie_m2", "habitaciones", "banos", "garajes", "antiguedad_anios",
        "ratio_banos_habitacion", "m2_por_habitacion", "ratio_sup_distrital",
    ]
    columnas_categoricas = ["distrito", "submercado_cluster", "tipologia"]
    pipe_numerico = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
    pipe_categorico = Pipeline(
        [("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    )
    preprocesador = ColumnTransformer(
        transformers=[
            ("num", pipe_numerico, columnas_numericas),
            ("cat", pipe_categorico, columnas_categoricas),
        ],
        remainder="drop",
    )
    X_train_preparado = preprocesador.fit_transform(X_train_eng)
    X_test_preparado = preprocesador.transform(X_test_eng)
    y_train_log_m2 = np.log1p(y_train_usd.to_numpy() / X_train["superficie_m2"].to_numpy())

    modelos = {
        "Ridge": Ridge(alpha=1.5, random_state=42),
        "RandomForest": RandomForestRegressor(
            n_estimators=100, max_depth=16, random_state=42, n_jobs=-1
        ),
        "CatBoost": CatBoostRegressor(
            iterations=400,
            depth=7,
            learning_rate=0.101,
            l2_leaf_reg=6.22,
            random_seed=42,
            verbose=False,
        ),
        "LightGBM": lgb.LGBMRegressor(
            n_estimators=400,
            max_depth=7,
            learning_rate=0.08,
            num_leaves=63,
            random_state=42,
            verbose=-1,
        ),
        "XGBoost": xgb.XGBRegressor(
            n_estimators=400,
            max_depth=7,
            learning_rate=0.08,
            reg_lambda=6.0,
            random_state=42,
        ),
    }

    for nombre, modelo in modelos.items():
        print(f"Entrenando {nombre}...")
        modelo.fit(X_train_preparado, y_train_log_m2)

    with (RAIZ / "reports" / "experimentos" / "configuracion_ensamble.json").open(
        encoding="utf-8"
    ) as archivo:
        pesos = json.load(archivo)["pesos_ensamble"]

    nombres_modelo = {
        "w_cb": "CatBoost",
        "w_rf": "RandomForest",
        "w_rd": "Ridge",
        "w_lgb": "LightGBM",
        "w_xgb": "XGBoost",
    }
    prediccion_log_m2 = sum(
        pesos[clave] * modelos[nombre].predict(X_test_preparado)
        for clave, nombre in nombres_modelo.items()
    )
    precio_test_predicho = np.expm1(prediccion_log_m2) * X_test["superficie_m2"].to_numpy()
    metricas = evaluar(y_test_usd.to_numpy(), precio_test_predicho)
    metricas_bundle = {
        "mae_usd": float(metricas["MAE (US$)"]),
        "rmse_usd": float(metricas["RMSE (US$)"]),
        "medape": float(metricas["Error % mediano"]),
        "acierto_10": float(metricas["Anuncios con error <= 10%"]),
    }

    # Persistir los árboles como estructuras Python evita el handle C++ de LightGBM.
    lgb_original = modelos["LightGBM"]
    lgb_portable = LightGBMSerializado(lgb_original.booster_.dump_model())
    muestra_verificacion = X_test_preparado[:16]
    if not np.allclose(
        lgb_original.predict(muestra_verificacion),
        lgb_portable.predict(muestra_verificacion),
        rtol=1e-10,
        atol=1e-10,
    ):
        raise RuntimeError("La serialización portable de LightGBM no coincide con el Booster original.")
    modelos["LightGBM"] = lgb_portable

    motor = {
        "clusterer": clusterer,
        "generador_features": generador_features,
        "preprocesador": preprocesador,
        "modelos": modelos,
        "pesos": pesos,
        "catboost_model": modelos["CatBoost"],
        "metricas": metricas_bundle,
        "intervalo_error": metricas_bundle["medape"],
    }
    ruta_bundle = RAIZ / "models" / "modelo_inmobiliario_tf1.joblib"
    ruta_bundle.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(motor, ruta_bundle, compress=3)

    print(f"Bundle guardado en: {ruta_bundle}")
    print(f"MedAPE en test ciego: {metricas_bundle['medape']:.2%}")
    print(f"Tamaño: {ruta_bundle.stat().st_size / (1024 ** 2):.1f} MB")


if __name__ == "__main__":
    main()
