"""Entrenamiento del ensamble, compartido por el artefacto final y la calibración."""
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

from src.ingenieria import (
    ClusteringArquetiposDepartamento,
    GeneradorCaracteristicasInmobiliarias,
)
from src.modelos import EnsamblePonderadoPrecioM2

NUMERICAS = [
    "superficie_m2",
    "habitaciones",
    "banos",
    "garajes",
    "antiguedad_anios",
    "ratio_banos_habitacion",
    "m2_por_habitacion",
    "ratio_sup_distrital",
]
CATEGORICAS = ["distrito", "submercado_cluster", "tipologia"]

# Pesos calibrados con Optuna sobre la ventana de validación (2024-T3/T4)
PESOS = {
    "w_cb": 0.1800,
    "w_rf": 0.0850,
    "w_rd": 0.0233,
    "w_lgb": 0.1276,
    "w_xgb": 0.5841,
}


def ajustar(X, precio_usd):
    """Ajusta clustering, características y los cinco modelos con los datos recibidos."""
    clusterer = ClusteringArquetiposDepartamento(n_clusters=4, random_state=42).fit(X)
    generador = GeneradorCaracteristicasInmobiliarias().fit(X)
    X_eng = generador.transform(clusterer.transform(X))

    preprocesador = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler())]), NUMERICAS),
            ("cat", Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAS),
        ],
        remainder="drop",
    )
    X_prep = preprocesador.fit_transform(X_eng)
    y = np.log1p(precio_usd.to_numpy() / X["superficie_m2"].to_numpy())

    cb = CatBoostRegressor(
        iterations=400, depth=7, learning_rate=0.101, l2_leaf_reg=6.22, random_seed=42, verbose=False,
        allow_writing_files=False,
    ).fit(X_prep, y)
    rf = RandomForestRegressor(n_estimators=100, max_depth=16, random_state=42, n_jobs=-1).fit(X_prep, y)
    rd = Ridge(alpha=1.5, random_state=42).fit(X_prep, y)
    lgbm = lgb.LGBMRegressor(
        n_estimators=400, max_depth=7, learning_rate=0.08, num_leaves=63, random_state=42, verbose=-1
    ).fit(X_prep, y)
    xgbm = xgb.XGBRegressor(
        n_estimators=400, max_depth=7, learning_rate=0.08, reg_lambda=6.0, random_state=42
    ).fit(X_prep, y)

    ensamble = EnsamblePonderadoPrecioM2(
        pipe_cb=Pipeline([("prep", preprocesador), ("reg", cb)]),
        pipe_rf=Pipeline([("prep", preprocesador), ("reg", rf)]),
        pipe_rd=Pipeline([("prep", preprocesador), ("reg", rd)]),
        pipe_lgb=Pipeline([("prep", preprocesador), ("reg", lgbm)]),
        pipe_xgb=Pipeline([("prep", preprocesador), ("reg", xgbm)]),
        **PESOS,
    )
    return {
        "ensamble": ensamble,
        "clusterer": clusterer,
        "generador_features": generador,
        "preprocesador": preprocesador,
        "catboost_model": cb,
        "pesos": PESOS,
    }


def predecir(motor, X):
    """Precio de oferta en dólares que da el ensamble, sin ajuste de mercado."""
    return motor["ensamble"].predict(motor["generador_features"].transform(motor["clusterer"].transform(X)))
