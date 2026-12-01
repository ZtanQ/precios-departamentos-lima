"""Rutas y constantes compartidas por todo el proyecto.

Si una decisión del equipo cambia (por ejemplo, el año de corte del
entrenamiento), se cambia aquí una sola vez y todos los notebooks la toman.
"""
from pathlib import Path

# Rutas
RAIZ = Path(__file__).resolve().parents[1]
DATA_RAW = RAIZ / "data" / "raw"
DATA_PROCESSED = RAIZ / "data" / "processed"
MODELS = RAIZ / "models"
FIGURES = RAIZ / "reports" / "figures"

ARCHIVO_EXCEL = DATA_RAW / "precios-inmobiliarios-bd-desagregada-venta-2026-1.xlsx"
ARCHIVO_PARQUET = DATA_RAW / "precios_venta_bcrp_2026_1.parquet"

# Semilla para que los resultados se repitan igual en todas las computadoras
SEMILLA = 42

# Separación temporal (corte 70/30: 2022-2024 vs 2025-2026-T1)
ANIO_FIN_TRAIN = 2024      # entrenamiento: anuncios hasta 2024
ANIO_INICIO_TEST = 2025    # evaluación: anuncios de 2025 en adelante

# TF1: ordinal trimestral = año * 4 + trimestre - 1.
TF1_INICIO = 2022 * 4
TF1_FIN_AJUSTE = 2024 * 4 + 1  # 2024-T2, inclusive
TF1_FIN_VALIDACION = 2024 * 4 + 3  # 2024-T4, inclusive
TF1_FIN = 2026 * 4  # 2026-T1, inclusive

# Variable objetivo
OBJETIVO = "precio_usd"

# Nombres originales del Excel -> nombres cortos para el código.
# Antes de aplicar el mapa se quitan los espacios sobrantes
# (en el Excel, "Superficie " trae un espacio al final).
NOMBRES_COLUMNAS = {
    "Unnamed: 0": "periodo",
    "Año": "anio",
    "Trimestre": "trimestre",
    "Precio en dólares corrientes": "precio_usd",
    "Tipo de cambio": "tipo_cambio",
    "IPC": "ipc",
    "Precio en soles corrientes": "precio_soles",
    "Precio en soles constantes de 2009": "precio_soles_2009",
    "Distrito": "distrito",
    "Superficie": "superficie_m2",
    "Número de habitaciones": "habitaciones",
    "Número de baños": "banos",
    "Número de garajes": "garajes",
    "Piso de ubicación": "piso",
    "Vista al exterior": "vista_exterior",
    "Años de antigüedad": "antiguedad_anios",
}

# Columnas que nunca deben entrar al modelo:
# - fuga de datos: son el precio objetivo convertido a soles
# - redundantes: solo repiten la información del período
COLUMNAS_FUGA = ["precio_soles", "precio_soles_2009"]
COLUMNAS_REDUNDANTES = ["periodo", "tipo_cambio", "ipc"]
