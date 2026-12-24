"""Genera el artefacto que usa app.py: modelo, ajuste de mercado, rango y comparables.

Todas las cifras que muestra la aplicación salen de aquí y quedan también en
reports/producto/metricas.json.
"""
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.entrenamiento import ajustar, predecir

import joblib
import numpy as np
import pandas as pd

from src.baseline import ReglaMercadoM2
from src.calibracion import COBERTURA, calibrar, etiqueta, evaluar_por_trimestre, periodo, resumir
from src.datos import cargar_datos
from src.preparacion import preparar_base_actual
from src.validacion import construir_entrega, separar_xy

NUMEROS = ["superficie_m2", "habitaciones", "banos", "garajes", "antiguedad_anios"]


def historial(motor, datos):
    X, y = separar_xy(datos)
    return pd.DataFrame({"periodo": periodo(datos), "distrito": datos.distrito, "real": y,
                         "modelo": predecir(motor, X)})


def main():
    print("Preparando los anuncios...", flush=True)
    base = construir_entrega(preparar_base_actual(cargar_datos(), conservar_id=True))
    limpio = base.incluido_iqr_final.fillna(False)
    limpio_seleccion = base.incluido_iqr_seleccion.fillna(False)
    seleccion = base[base.particion.eq("entrenamiento") & limpio_seleccion]
    validacion = base[base.particion.eq("validacion") & limpio_seleccion]
    final = base[base.particion.ne("prueba") & limpio]
    prueba = base[base.particion.eq("prueba") & limpio]

    print(f"Modelo de calibración: {len(seleccion):,} anuncios, hasta 2024-T2...", flush=True)
    previo = ajustar(*separar_xy(seleccion))
    print(f"Modelo final: {len(final):,} anuncios, hasta 2024-T4...", flush=True)
    X_final, y_final = separar_xy(final)
    motor = ajustar(X_final, y_final)

    # 2024-T4 se predice con el modelo que no lo vio; de 2025 en adelante, con el final.
    ultimo_validacion = validacion[periodo(validacion).eq(periodo(validacion).max())]
    h = pd.concat([historial(previo, ultimo_validacion), historial(motor, prueba)], ignore_index=True)
    evaluado = evaluar_por_trimestre(h)
    sin_rango = evaluado.drop(columns=["bajo", "alto"])

    X_prueba, y_prueba = separar_xy(prueba)
    regla = ReglaMercadoM2().fit(X_final, y_final)
    simple = pd.DataFrame({"real": y_prueba.to_numpy(), "ajustado": regla.predict(X_prueba)})

    corte = h.periodo.max()
    # Para estimaciones de hoy se calibra con el último trimestre disponible.
    ultimo = h[h.periodo.eq(corte)]
    calibracion = calibrar(ultimo.real / ultimo.modelo) | {"trimestre": etiqueta(corte)}
    metricas = {
        "entrenamiento": {"anuncios": len(final), "desde": "2022-T1", "hasta": "2024-T4"},
        "prueba": {"anuncios": len(prueba), "desde": "2025-T1", "hasta": etiqueta(corte)},
        "cobertura_objetivo_pct": round(COBERTURA * 100),
        "calibracion_vigente": {k: round(v, 4) if isinstance(v, float) else v for k, v in calibracion.items()},
        "regla_simple": resumir(simple),
        "modelo_sin_ajuste": resumir(sin_rango, "modelo"),
        "modelo_con_ajuste": resumir(evaluado),
        "por_trimestre": {
            etiqueta(p): {"sin_ajuste": resumir(g.drop(columns=["bajo", "alto"]), "modelo"), "con_ajuste": resumir(g)}
            for p, g in evaluado.groupby("periodo")
        },
        "por_distrito": {d: resumir(g) for d, g in evaluado.groupby("distrito")},
    }

    limpios = base[limpio]
    mercado = (
        pd.DataFrame({"distrito": limpios.distrito, "periodo": periodo(limpios),
                      "usd_m2": limpios.precio_usd / limpios.superficie_m2})
        .groupby(["distrito", "periodo"]).usd_m2.agg(usd_m2="median", anuncios="size").reset_index()
    )
    recientes = limpios[periodo(limpios).gt(corte - 4)]
    X_eng = motor["generador_features"].transform(motor["clusterer"].transform(X_final))
    motor |= {
        "media_preparada": np.asarray(motor["preprocesador"].transform(X_eng), dtype=float).mean(axis=0),
        "calibracion": calibracion,
        "metricas": metricas,
        "limites": {c: [float(final[c].quantile(q)) for q in (0.005, 0.995)] for c in NUMEROS},
        "comparables": recientes[["anio", "trimestre", "distrito", *NUMEROS, "precio_usd"]].reset_index(drop=True),
        "mercado": mercado,
    }

    (RAIZ / "models").mkdir(exist_ok=True)
    joblib.dump(motor, RAIZ / "models" / "modelo_inmobiliario_tf1.joblib", compress=3)
    salida = RAIZ / "reports" / "producto"
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "metricas.json").write_text(json.dumps(metricas, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in metricas.items() if k != "por_distrito"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
