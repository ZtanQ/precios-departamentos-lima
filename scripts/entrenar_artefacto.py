"""Genera y serializa el artefacto del ensamble TF1 para inferencia en app.py y Docker."""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from catboost import CatBoostRegressor
import lightgbm as lgb
import xgboost as xgb

from src.datos import cargar_datos
from src.ingenieria import (
    ClusteringArquetiposDepartamento,
    GeneradorCaracteristicasInmobiliarias,
)
from src.modelos import EnsamblePonderadoPrecioM2
from src.preparacion import preparar_base_actual
from src.validacion import construir_entrega, separar_xy


def main():
    print("Cargando y preparando base de entrenamiento...")
    base_limpia = preparar_base_actual(cargar_datos(), conservar_id=True)
    base_modelado = construir_entrega(base_limpia)

    train_final = base_modelado.loc[
        base_modelado.particion.ne("prueba")
        & base_modelado.incluido_iqr_final.fillna(False)
    ].copy()
    X_tr_raw, y_tr_usd = separar_xy(train_final)

    print(f"Ajustando clustering físico e ingeniería de características (N={len(X_tr_raw):,})...")
    clusterer = ClusteringArquetiposDepartamento(n_clusters=4, random_state=42).fit(X_tr_raw)
    gen_features = GeneradorCaracteristicasInmobiliarias().fit(X_tr_raw)
    X_tr_eng = gen_features.transform(clusterer.transform(X_tr_raw))

    num_cols = [
        "superficie_m2",
        "habitaciones",
        "banos",
        "garajes",
        "antiguedad_anios",
        "ratio_banos_habitacion",
        "m2_por_habitacion",
        "ratio_sup_distrital",
    ]
    cat_cols = ["distrito", "submercado_cluster", "tipologia"]

    preprocesador = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler())]), num_cols),
            ("cat", Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ],
        remainder="drop",
    )

    X_tr_prep = preprocesador.fit_transform(X_tr_eng)
    y_log_m2 = np.log1p(y_tr_usd.to_numpy() / X_tr_raw["superficie_m2"].to_numpy())

    # Pesos calibrados con Optuna sobre la ventana de validación (2024-T3/T4)
    pesos = {
        "w_cb": 0.1800,
        "w_rf": 0.0850,
        "w_rd": 0.0233,
        "w_lgb": 0.1276,
        "w_xgb": 0.5841,
    }

    print("Entrenando los 5 estimadores del ensamble...")
    cb = CatBoostRegressor(
        iterations=400, depth=7, learning_rate=0.101, l2_leaf_reg=6.22, random_seed=42, verbose=False
    ).fit(X_tr_prep, y_log_m2)
    rf = RandomForestRegressor(n_estimators=100, max_depth=16, random_state=42, n_jobs=-1).fit(X_tr_prep, y_log_m2)
    rd = Ridge(alpha=1.5, random_state=42).fit(X_tr_prep, y_log_m2)
    lgbm = lgb.LGBMRegressor(
        n_estimators=400, max_depth=7, learning_rate=0.08, num_leaves=63, random_state=42, verbose=-1
    ).fit(X_tr_prep, y_log_m2)
    xgbm = xgb.XGBRegressor(
        n_estimators=400, max_depth=7, learning_rate=0.08, reg_lambda=6.0, random_state=42
    ).fit(X_tr_prep, y_log_m2)

    ensamble = EnsamblePonderadoPrecioM2(
        pipe_cb=Pipeline([("prep", preprocesador), ("reg", cb)]),
        pipe_rf=Pipeline([("prep", preprocesador), ("reg", rf)]),
        pipe_rd=Pipeline([("prep", preprocesador), ("reg", rd)]),
        pipe_lgb=Pipeline([("prep", preprocesador), ("reg", lgbm)]),
        pipe_xgb=Pipeline([("prep", preprocesador), ("reg", xgbm)]),
        **pesos,
    )

    modelos_dir = RAIZ / "models"
    modelos_dir.mkdir(exist_ok=True)
    joblib.dump(clusterer, modelos_dir / "clusterer_tf1.joblib")
    joblib.dump(
        {
            "ensamble": ensamble,
            "clusterer": clusterer,
            "generador_features": gen_features,
            "preprocesador": preprocesador,
            "catboost_model": cb,
            "pesos": pesos,
        },
        modelos_dir / "modelo_inmobiliario_tf1.joblib",
        compress=3,
    )
    print(f"Artefactos guardados en {modelos_dir}")


if __name__ == "__main__":
    main()

