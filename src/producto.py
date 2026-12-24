"""Funciones que usa la aplicación. Sin Streamlit, para poder probarlas."""
import io

import numpy as np
import pandas as pd

from src.calibracion import etiqueta
from src.entrenamiento import predecir

ENTRADAS = ["distrito", "superficie_m2", "habitaciones", "banos", "garajes", "antiguedad_anios"]
NOMBRES = {
    "superficie_m2": "superficie",
    "habitaciones": "dormitorios",
    "banos": "baños",
    "garajes": "cocheras",
    "antiguedad_anios": "antigüedad",
}
MAX_FILAS = 2000


def estimar(motor, X):
    """Precio central y rango en dólares, con el ajuste de mercado vigente."""
    c = motor["calibracion"]
    modelo = predecir(motor, X[ENTRADAS])
    return pd.DataFrame(
        {"precio": modelo * c["factor"], "bajo": modelo * c["bajo"], "alto": modelo * c["alto"]}, index=X.index
    )


def opinar(pedido, bajo, alto):
    """Ubica un precio pedido respecto del rango."""
    if pedido < bajo:
        return "debajo"
    return "encima" if pedido > alto else "dentro"


def fuera_de_lo_visto(motor, fila):
    """Características poco frecuentes en los anuncios con los que aprendió el modelo."""
    avisos = []
    for columna, (minimo, maximo) in motor["limites"].items():
        valor = fila[columna]
        if pd.notna(valor) and not minimo <= valor <= maximo:
            avisos.append(f"{NOMBRES[columna]} ({valor:g}; lo habitual va de {minimo:g} a {maximo:g})")
    return avisos


def buscar_comparables(motor, fila, cuantos=6):
    """Anuncios del mismo distrito y los últimos cuatro trimestres, del más parecido al menos."""
    d = motor["comparables"]
    d = d[d["distrito"].eq(fila["distrito"])]
    d = d[d["superficie_m2"].between(fila["superficie_m2"] * 0.75, fila["superficie_m2"] * 1.25)].copy()
    distancia = (
        (np.log(d["superficie_m2"] / fila["superficie_m2"]).abs() * 6)
        + (d["habitaciones"] - fila["habitaciones"]).abs().fillna(1)
        + (d["banos"] - fila["banos"]).abs().fillna(1) * 0.7
        + (d["garajes"] - fila["garajes"]).abs().fillna(1) * 0.7
        + (d["antiguedad_anios"] - fila["antiguedad_anios"]).abs().fillna(10) / 10
    )
    return d.assign(_d=distancia).sort_values("_d").drop(columns="_d").head(cuantos).reset_index(drop=True)


def resumen_distritos(motor):
    """Mediana de US$/m² del último trimestre y cambio frente al mismo trimestre del año anterior."""
    m = motor["mercado"]
    corte = m["periodo"].max()
    ahora = m[m["periodo"].eq(corte)].set_index("distrito")
    antes = m[m["periodo"].eq(corte - 4)].set_index("distrito")
    tabla = ahora[["usd_m2", "anuncios"]].copy()
    suficiente = tabla["anuncios"].ge(15) & antes["anuncios"].reindex(tabla.index).ge(15)
    tabla["cambio_pct"] = ((tabla["usd_m2"] / antes["usd_m2"].reindex(tabla.index) - 1) * 100).where(suficiente)
    return tabla.sort_values("usd_m2", ascending=False).reset_index(), etiqueta(corte)


def valorar_lote(motor, archivo):
    """Valora una tabla de departamentos. Devuelve (resultado, problemas)."""
    datos = archivo.copy()
    datos.columns = [str(c).strip().lower() for c in datos.columns]
    faltan = [c for c in ENTRADAS if c not in datos]
    if faltan:
        raise ValueError("Faltan columnas: " + ", ".join(faltan))
    if len(datos) > MAX_FILAS:
        raise ValueError(f"El archivo tiene {len(datos):,} filas y el máximo es {MAX_FILAS:,}.")

    conocidos = {d.lower(): d for d in motor["generador_features"].medianas_sup_distrito_}
    datos["distrito"] = datos["distrito"].astype(str).str.strip().str.lower().map(conocidos)
    numericas = ENTRADAS[1:] + (["precio_pedido"] if "precio_pedido" in datos else [])
    for c in numericas:
        datos[c] = pd.to_numeric(datos[c], errors="coerce")

    valida = datos["distrito"].notna() & datos["superficie_m2"].gt(10)
    problemas = [f"Fila {i + 2}: distrito o superficie no válidos" for i in np.flatnonzero(~valida)]
    datos = datos[valida].copy()
    if datos.empty:
        return datos, problemas
    datos = datos.join(estimar(motor, datos).round(-2))
    if "precio_pedido" in datos:
        datos["lectura"] = [
            "" if pd.isna(p) else {"debajo": "Por debajo del rango", "dentro": "Dentro del rango",
                                   "encima": "Por encima del rango"}[opinar(p, b, a)]
            for p, b, a in zip(datos["precio_pedido"], datos["bajo"], datos["alto"])
        ]
    return datos, problemas


def leer_csv(archivo):
    """Lee un CSV separado por coma o punto y coma. Rechaza archivos vacíos con un mensaje claro."""
    texto = archivo.read().decode("utf-8-sig")
    if not texto.strip():
        raise ValueError("El archivo está vacío.")
    return pd.read_csv(io.StringIO(texto), sep=";" if ";" in texto.splitlines()[0] else ",")
