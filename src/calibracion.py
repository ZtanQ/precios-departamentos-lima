"""Ajuste de mercado y rango de precio.

El ensamble aprende con anuncios de 2022 a 2024 y no recibe la fecha, así que se
queda corto cuando el mercado sube. Aquí se corrige sin reentrenar: se mira qué tan
corto quedó en el trimestre anterior y se usa la dispersión de esos mismos errores
para dar un rango. Al evaluar un trimestre solo se usan trimestres ya terminados.
"""
import numpy as np
import pandas as pd

COBERTURA = 0.80


def periodo(df):
    return df["anio"].astype(int) * 4 + df["trimestre"].astype(int) - 1


def etiqueta(p):
    return f"{p // 4}-T{p % 4 + 1}"


def calibrar(razon, cobertura=COBERTURA):
    """Resume razones precio real / precio del modelo en un factor central y dos extremos."""
    razon = np.asarray(razon, dtype=float)
    if len(razon) < 30:
        raise ValueError("Se necesitan al menos 30 anuncios para calibrar el rango.")
    cola = (1 - cobertura) / 2
    bajo, centro, alto = np.quantile(razon, [cola, 0.5, 1 - cola])
    return {"factor": float(centro), "bajo": float(bajo), "alto": float(alto), "n": int(len(razon))}


def evaluar_por_trimestre(historial, cobertura=COBERTURA):
    """Avanza trimestre a trimestre: calibra con el anterior y mide en el siguiente.

    `historial` tiene columnas periodo, real y modelo. El primer trimestre solo calibra.
    """
    filas = []
    periodos = sorted(historial["periodo"].unique())
    for previo, actual in zip(periodos, periodos[1:]):
        base, prueba = (historial[historial["periodo"].eq(p)] for p in (previo, actual))
        c = calibrar(base["real"] / base["modelo"], cobertura)
        filas.append(
            prueba.assign(
                ajustado=prueba["modelo"] * c["factor"],
                bajo=prueba["modelo"] * c["bajo"],
                alto=prueba["modelo"] * c["alto"],
            )
        )
    return pd.concat(filas)


def resumir(evaluado, columna="ajustado"):
    error = (evaluado["real"] - evaluado[columna]).abs()
    relativo = error / evaluado["real"]
    salida = {
        "anuncios": int(len(evaluado)),
        "mae_usd": round(float(error.mean())),
        "error_mediano_pct": round(float(relativo.median() * 100), 2),
        "dentro_10_pct": round(float((relativo <= 0.10).mean() * 100), 2),
        "sesgo_mediano_pct": round(float((evaluado["real"] / evaluado[columna] - 1).median() * 100), 2),
    }
    if "bajo" in evaluado:
        dentro = evaluado["real"].between(evaluado["bajo"], evaluado["alto"])
        salida["cobertura_pct"] = round(float(dentro.mean() * 100), 1)
    return salida
