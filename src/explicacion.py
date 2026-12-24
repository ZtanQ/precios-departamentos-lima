"""Descompone el precio del ensamble completo en el efecto de cada característica.

Los cinco modelos predicen el logaritmo del precio por m², así que sus aportes se
suman con los mismos pesos del ensamble y el resultado cuadra: base + aportes = predicción.
"""
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from catboost import Pool

GRUPOS = {
    "distrito": "Distrito",
    "superficie_m2": "Tamaño",
    "ratio_sup_distrital": "Tamaño",
    "m2_por_habitacion": "Distribución",
    "habitaciones": "Distribución",
    "tipologia": "Distribución",
    "submercado_cluster": "Distribución",
    "banos": "Baños",
    "ratio_banos_habitacion": "Baños",
    "garajes": "Cocheras",
    "antiguedad_anios": "Antigüedad",
}


def grupo(columna):
    nombre = columna.split("__", 1)[1]
    for clave in sorted(GRUPOS, key=len, reverse=True):
        if nombre.startswith(clave):
            return GRUPOS[clave]
    raise KeyError(columna)


def aportes(motor, X):
    """Devuelve (base, aportes por grupo) en logaritmo de US$/m² para una sola fila."""
    e = motor["ensamble"]
    fila = motor["generador_features"].transform(motor["clusterer"].transform(X))
    Z = np.asarray(motor["preprocesador"].transform(fila), dtype=float)
    modelo = {n: getattr(e, f"pipe_{n}").steps[-1][1] for n in ("cb", "rf", "rd", "lgb", "xgb")}

    por_modelo = {
        "cb": modelo["cb"].get_feature_importance(Pool(Z), type="ShapValues")[0],
        "lgb": np.asarray(modelo["lgb"].predict(Z, pred_contrib=True))[0],
        "xgb": modelo["xgb"].get_booster().predict(xgb.DMatrix(Z), pred_contribs=True)[0],
    }
    bosque = shap.TreeExplainer(modelo["rf"], feature_perturbation="tree_path_dependent")
    por_modelo["rf"] = np.append(bosque.shap_values(Z, check_additivity=False)[0], np.ravel(bosque.expected_value)[0])
    # Modelo lineal: aporte respecto del promedio de entrenamiento.
    lineal, media = modelo["rd"], motor["media_preparada"]
    por_modelo["rd"] = np.append(lineal.coef_ * (Z[0] - media), lineal.intercept_ + lineal.coef_ @ media)

    pesos = {n: getattr(e, f"w_{n}") for n in por_modelo}
    total = sum(pesos[n] * por_modelo[n] for n in por_modelo) / sum(pesos.values())
    columnas = [grupo(c) for c in motor["preprocesador"].get_feature_names_out()]
    return float(total[-1]), pd.Series(total[:-1]).groupby(columnas).sum()
