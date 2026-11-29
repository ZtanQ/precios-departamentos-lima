"""Interfaz de predicción del modelo TF1 para departamentos en Lima."""
from pathlib import Path
import sys

RAIZ = Path(__file__).resolve().parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st


RUTA_MODELO = RAIZ / "models" / "modelo_inmobiliario_tf1.joblib"
PESOS_MODELO = {
    "w_cb": "CatBoost",
    "w_rf": "RandomForest",
    "w_rd": "Ridge",
    "w_lgb": "LightGBM",
    "w_xgb": "XGBoost",
}
ERROR_MEDIANO = 0.1111

st.set_page_config(
    page_title="Lima Valor | Estimador inmobiliario",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

@st.cache_resource(show_spinner="Cargando el modelo de valoración…")
def cargar_motor():
    """Carga una vez el bundle serializado que genera el notebook TF1."""
    if not RUTA_MODELO.is_file():
        return None

    motor = joblib.load(RUTA_MODELO)
    requeridos = {
        "clusterer",
        "generador_features",
        "preprocesador",
        "modelos",
        "pesos",
        "catboost_model",
    }
    faltantes = requeridos.difference(motor)
    if faltantes:
        raise ValueError(f"Al bundle le faltan claves: {', '.join(sorted(faltantes))}")
    return motor


def construir_entrada(propiedad):
    return pd.DataFrame(
        [
            {
                "distrito": propiedad["distrito"],
                "superficie_m2": float(propiedad["superficie_m2"]),
                "habitaciones": float(propiedad["habitaciones"]),
                "banos": float(propiedad["banos"]),
                "garajes": float(propiedad["garajes"]),
                "antiguedad_anios": float(propiedad["antiguedad_anios"]),
            }
        ]
    )


def preparar_entrada(motor, datos):
    agrupado = motor["clusterer"].transform(datos)
    return motor["generador_features"].transform(agrupado)


def predecir(motor, datos_ingenieria):
    """Combina las predicciones base en escala logarítmica de US$/m²."""
    matriz = motor["preprocesador"].transform(datos_ingenieria)
    pesos = motor["pesos"]
    modelos = motor["modelos"]

    suma_pesos = sum(float(pesos.get(clave, 0.0)) for clave in PESOS_MODELO)
    if suma_pesos <= 0:
        raise ValueError("El bundle no contiene pesos positivos para el ensamble.")

    prediccion_log_m2 = sum(
        (float(pesos.get(clave, 0.0)) / suma_pesos)
        * float(np.asarray(modelos[nombre].predict(matriz)).ravel()[0])
        for clave, nombre in PESOS_MODELO.items()
        if float(pesos.get(clave, 0.0)) > 0
    )
    return float(np.expm1(prediccion_log_m2)), matriz


st.caption("Lima Valor · Modelo TF1")
st.title("Una referencia clara para valorar tu departamento")
st.markdown(
    "Estimación del precio de oferta a partir del distrito y las características del inmueble, "
    "con un ensamble entrenado sobre anuncios de Lima Metropolitana."
)

try:
    motor = cargar_motor()
except Exception as exc:
    st.error("No se pudo abrir el artefacto del modelo.")
    st.markdown(
        "El modelo se guardó con las versiones fijadas en `requirements.txt`. "
        "Inicia Streamlit desde el entorno virtual del proyecto:"
    )
    st.code(r".\.venv\Scripts\python.exe -m streamlit run app.py", language="powershell")
    st.caption(f"Python activo: `{sys.executable}` · Detalle técnico: {type(exc).__name__}: {exc}")
    st.stop()

if motor is None:
    st.error("La aplicación está lista, pero aún falta publicar el modelo entrenado.")
    st.markdown(
        f"Genera `{RUTA_MODELO.relative_to(RAIZ).as_posix()}` desde la raíz del proyecto y súbelo al repositorio junto con la app."
    )
    st.code("python scripts/generar_bundle_tf1.py", language="bash")
    st.caption("Después, publica el archivo del modelo en el mismo repositorio de Streamlit Community Cloud.")
    st.stop()


with st.sidebar:
    st.markdown("### Características del inmueble")
    st.caption("Completa los datos para obtener una estimación actualizada.")

    distritos = sorted(motor["clusterer"].mapa_distrito_cluster_.keys())
    distrito_inicial = distritos.index("Miraflores") if "Miraflores" in distritos else 0

    with st.form("formulario_inmueble", border=True):
        distrito = st.selectbox("Distrito", distritos, index=distrito_inicial)
        superficie = st.slider(
            "Área total",
            min_value=25,
            max_value=350,
            value=90,
            step=5,
            format="%d m²",
        )
        col_hab, col_banos = st.columns(2)
        with col_hab:
            habitaciones = st.number_input("Dormitorios", min_value=1, max_value=6, value=3, step=1)
        with col_banos:
            banos = st.number_input("Baños", min_value=1.0, max_value=6.0, value=2.0, step=0.5)
        col_garajes, col_antiguedad = st.columns(2)
        with col_garajes:
            garajes = st.selectbox("Cocheras", options=[0, 1, 2, 3, 4], index=1)
        with col_antiguedad:
            antiguedad = st.number_input("Antigüedad (años)", min_value=0, max_value=60, value=5, step=1)
        enviar = st.form_submit_button("Actualizar estimación", type="primary", width="stretch")

    st.divider()
    st.caption("Modelo entrenado con anuncios de departamentos del BCRP. Moneda de salida: dólares estadounidenses.")


if enviar:
    propiedad_enviada = {
        "distrito": distrito,
        "superficie_m2": superficie,
        "habitaciones": habitaciones,
        "banos": banos,
        "garajes": garajes,
        "antiguedad_anios": antiguedad,
    }

    st.session_state.pop("estimacion_actual", None)
    datos = construir_entrada(propiedad_enviada)
    datos_ingenieria = preparar_entrada(motor, datos)
    try:
        precio_m2, matriz = predecir(motor, datos_ingenieria)
    except Exception as exc:
        st.error("No se pudo calcular la estimación para esta entrada.")
        st.caption(f"Detalle técnico: {type(exc).__name__}. Comprueba que el artefacto corresponda a este proyecto.")
        st.stop()

    st.session_state["propiedad_actual"] = propiedad_enviada
    st.session_state["estimacion_actual"] = {
        "precio_m2": precio_m2,
        "matriz": matriz,
        "datos_ingenieria": datos_ingenieria,
    }
    st.session_state["mostrar_shap"] = False

if "estimacion_actual" not in st.session_state:
    st.info("Completa las características del inmueble y pulsa «Actualizar estimación» para obtener el resultado.")
    st.stop()

propiedad = st.session_state["propiedad_actual"]
estimacion = st.session_state["estimacion_actual"]
precio_m2 = estimacion["precio_m2"]
matriz = estimacion["matriz"]
datos_ingenieria = estimacion["datos_ingenieria"]

precio_total = precio_m2 * float(propiedad["superficie_m2"])
intervalo_error = float(motor.get("intervalo_error", ERROR_MEDIANO))
submercado = str(datos_ingenieria["submercado_cluster"].iloc[0])
tipologia = str(datos_ingenieria["tipologia"].iloc[0]).replace("_", " ")
m2_por_habitacion = float(datos_ingenieria["m2_por_habitacion"].iloc[0])
ratio_banos = float(datos_ingenieria["ratio_banos_habitacion"].iloc[0])

st.divider()
st.markdown(f"#### Estimación para {propiedad['distrito']}")
col_precio, col_unitario, col_referencia = st.columns([1.35, 1, 1])
with col_precio.container(border=True, height="stretch"):
    st.metric("Precio de oferta estimado", f"US$ {precio_total:,.0f}")
    st.caption(
        f"Rango comercial de referencia: US$ {precio_total * (1 - intervalo_error):,.0f} – "
        f"US$ {precio_total * (1 + intervalo_error):,.0f}"
    )
with col_unitario.container(border=True, height="stretch"):
    st.metric("Valor unitario", f"US$ {precio_m2:,.0f} / m²")
    st.caption("Estimación por metro cuadrado")
with col_referencia.container(border=True, height="stretch"):
    st.metric("Submercado", submercado.replace("_", " "))
    st.caption(f"Tipología: {tipologia}")

st.info(
    f"El rango se construye con el error porcentual mediano del conjunto de prueba (±{intervalo_error:.2%}). "
    "Es una referencia empírica, no un intervalo de confianza ni una tasación profesional."
)

tab_detalle, tab_shap = st.tabs(["Perfil del inmueble", "Explicación del modelo"])

with tab_detalle:
    st.subheader("Resumen de características")
    col_area, col_habitaciones, col_banos, col_garajes, col_antiguedad = st.columns(5)
    caracteristicas = [
        (col_area, "Área", f"{propiedad['superficie_m2']} m²"),
        (col_habitaciones, "Dormitorios", f"{propiedad['habitaciones']}"),
        (col_banos, "Baños", f"{propiedad['banos']:g}"),
        (col_garajes, "Cocheras", f"{propiedad['garajes']}"),
        (col_antiguedad, "Antigüedad", f"{propiedad['antiguedad_anios']} años"),
    ]
    for columna, etiqueta, valor in caracteristicas:
        with columna.container(border=True, height="stretch"):
            st.metric(etiqueta, valor)

    perfil = motor["clusterer"].perfil_clusters_enriquecido_
    if submercado in perfil.index:
        fila = perfil.loc[[submercado]].rename(
            columns={
                "n_distritos": "Distritos",
                "n_anuncios": "Anuncios de entrenamiento",
                "pct_mercado": "Participación (%)",
                "mediana_precio_usd": "Precio mediano (US$)",
                "mediana_m2": "Mediana (US$/m²)",
                "iqr_m2": "Dispersión IQR (US$/m²)",
                "mediana_superficie": "Área mediana (m²)",
                "mediana_antiguedad": "Antigüedad mediana (años)",
                "mediana_habitaciones": "Dormitorios medianos",
                "mediana_banos": "Baños medianos",
                "mediana_garajes": "Cocheras medianas",
                "distritos": "Distritos incluidos",
            }
        )
        st.markdown("#### Contexto del submercado")
        st.dataframe(fila, hide_index=True, width="stretch")
    st.caption(f"Amplitud: {m2_por_habitacion:.1f} m² por dormitorio · Baños por dormitorio: {ratio_banos:.2f}")

with tab_shap:
    st.subheader("Aportes locales del componente CatBoost")
    st.write(
        "La explicación muestra cómo cada variable mueve la predicción del CatBoost respecto de su valor base. "
        "Los aportes están en la escala logarítmica de US$/m² y corresponden a ese componente, no al ensamble completo."
    )
    if st.button("Generar explicación SHAP", key="generar_shap"):
        st.session_state["mostrar_shap"] = True

    if st.session_state.get("mostrar_shap", False):
        with st.spinner("Calculando explicación local…"):
            explicador = shap.TreeExplainer(motor["catboost_model"])
            valores_shap = explicador(matriz)
            nombres = motor["preprocesador"].get_feature_names_out()
            valores_shap.feature_names = [
                nombre.replace("num__", "")
                .replace("cat__", "")
                .replace("distrito_", "Distrito: ")
                .replace("submercado_cluster_", "Submercado: ")
                .replace("tipologia_", "Tipología: ")
                for nombre in nombres
            ]
            with plt.style.context("dark_background"):
                plt.figure(figsize=(10, 5.5), facecolor="#111C2E")
                shap.plots.waterfall(valores_shap[0], max_display=10, show=False)
                figura = plt.gcf()
                figura.set_facecolor("#111C2E")
                for eje in figura.axes:
                    eje.set_facecolor("#111C2E")
                figura.tight_layout()
                st.pyplot(figura, width="stretch")
                plt.close(figura)

st.divider()
st.caption(
    "Lima Valor · Estimación del precio de oferta a partir de anuncios históricos. "
    "La predicción requiere revisión junto con el estado, ubicación exacta y acabados del inmueble."
)
