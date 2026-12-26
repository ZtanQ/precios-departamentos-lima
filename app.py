"""Tasador de departamentos en Lima: precio de oferta estimado, rango y anuncios parecidos.

Uso: streamlit run app.py   (antes, python scripts/entrenar_artefacto.py)
"""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src import producto

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.calibracion import etiqueta
from src.explicacion import aportes

ARTEFACTO = RAIZ / "models" / "modelo_inmobiliario_tf1.joblib"
VERDE, TERRACOTA, GRIS, TINTA = "#0F5C4D", "#B4532A", "#A9A69C", "#1D2523"

st.set_page_config(page_title="Tasador de departamentos en Lima", layout="wide")
st.markdown(
    """<style>
    .block-container {max-width: 1180px; padding-top: 3.2rem;}
    .precio {font-size: clamp(2.6rem, 7vw, 4rem); font-weight: 650; line-height: 1.05; letter-spacing: -.02em;
             font-variant-numeric: tabular-nums; margin: .1rem 0 .3rem;}
    .rango {font-size: 1.1rem; margin-bottom: .6rem;}
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Cargando el modelo...")
def cargar_motor(_modificado):
    motor = joblib.load(ARTEFACTO)
    # Con pocas filas, repartir el bosque entre procesos tarda más que calcularlo.
    motor["ensamble"].pipe_rf.steps[-1][1].n_jobs = 1
    return motor


@st.cache_data(max_entries=500, show_spinner=False)
def valorar(_motor, modificado, X, escenarios):
    """Estimación, aportes y escenarios de un departamento. Se guarda para no repetir el cálculo."""
    precios = producto.estimar(_motor, pd.concat([X, escenarios], ignore_index=True)).round(-2)
    return precios.iloc[0], aportes(_motor, X)[1], precios.precio.iloc[1:].tolist()


if not ARTEFACTO.exists():
    st.title("Tasador de departamentos en Lima")
    st.error("Falta el modelo entrenado. Genéralo una sola vez con este comando y recarga la página:")
    st.code("python scripts/entrenar_artefacto.py", language="bash")
    st.stop()

modificado = ARTEFACTO.stat().st_mtime
motor = cargar_motor(modificado)
if "calibracion" not in motor:
    st.error("El modelo guardado es de una versión anterior. Vuelve a generarlo:")
    st.code("python scripts/entrenar_artefacto.py", language="bash")
    st.stop()

metricas = motor["metricas"]
con_ajuste = metricas["modelo_con_ajuste"]
corte = motor["calibracion"]["trimestre"]
distritos = sorted(motor["generador_features"].medianas_sup_distrito_)


def dolares(v):
    return f"US$ {v:,.0f}"


def limpio(grafico, alto):
    return (
        grafico.properties(height=alto, background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(labelColor="#5B615D", titleColor="#5B615D", gridColor="#E6E2D8", domainColor="#D9D5CB",
                        tickColor="#D9D5CB", labelFontSize=12, titleFontSize=12, titleFontWeight="normal")
    )


def grafico_rango(e, pedido):
    puntos = [("Estimado", e.precio, VERDE)] + ([("Precio pedido", pedido, TERRACOTA)] if pedido else [])
    extremos = [e.bajo, e.alto] + [p[1] for p in puntos]
    margen = (max(extremos) - min(extremos)) * 0.15
    x = alt.X("valor:Q", title=None, axis=alt.Axis(format="$,.0f", tickCount=5, grid=False),
              scale=alt.Scale(domain=[min(extremos) - margen, max(extremos) + margen], nice=False))
    banda = alt.Chart(pd.DataFrame({"valor": [e.bajo], "fin": [e.alto]})).mark_bar(
        height=16, color="#BFD8D1", cornerRadius=4).encode(x=x, x2="fin:Q")
    d = pd.DataFrame(puntos, columns=["nombre", "valor", "color"])
    d["posicion"] = [-22, 24][: len(d)]
    marcas = alt.Chart(d).mark_point(filled=True, size=190, opacity=1, stroke="#FBFAF7", strokeWidth=2).encode(
        x=x, color=alt.Color("color:N", scale=None),
        tooltip=[alt.Tooltip("nombre:N", title=" "), alt.Tooltip("valor:Q", title="US$", format=",.0f")])
    textos = [alt.Chart(d.iloc[[i]]).mark_text(dy=int(d.posicion[i]), fontSize=13, color=TINTA).encode(
        x=x, text="nombre:N") for i in range(len(d))]
    return limpio(alt.layer(banda, marcas, *textos), 110)


def grafico_aportes(serie):
    d = pd.DataFrame({"caracteristica": serie.index, "efecto": (np.exp(serie.to_numpy()) - 1) * 100})
    d = d.sort_values("efecto", key=abs, ascending=False)
    d["texto"] = d["efecto"].map(lambda v: f"{v:+.1f}%")
    d["color"] = np.where(d["efecto"] >= 0, VERDE, TERRACOTA)
    limite = float(max(d["efecto"].abs().max() * 1.35, 5))
    x = alt.X("efecto:Q", title=None, scale=alt.Scale(domain=[-limite, limite]),
              axis=alt.Axis(labels=False, ticks=False, domain=False, grid=False))
    y = alt.Y("caracteristica:N", title=None, sort=d["caracteristica"].tolist(),
              axis=alt.Axis(domain=False, ticks=False, labelFontSize=13, labelColor=TINTA))
    ayuda = [alt.Tooltip("caracteristica:N", title="Característica"), alt.Tooltip("texto:N", title="Efecto")]
    capas = [alt.Chart(d).mark_bar(height=16, cornerRadius=3).encode(
        x=x, y=y, color=alt.Color("color:N", scale=None), tooltip=ayuda)]
    for parte, lado, dx in ((d[d.efecto >= 0], "left", 6), (d[d.efecto < 0], "right", -6)):
        if not parte.empty:
            capas.append(alt.Chart(parte).mark_text(align=lado, dx=dx, fontSize=13, color=TINTA).encode(
                x=x, y=y, text="texto:N"))
    return limpio(alt.layer(*capas), 230)


st.title("Tasador de departamentos en Lima")
st.write(
    "Estima a cuánto se anunciaría un departamento y comprueba si un precio pedido está dentro de lo que muestra "
    f"el mercado. Usa anuncios reunidos por el Banco Central de Reserva hasta {corte}."
)

pestana_uno, pestana_mercado, pestana_lote, pestana_tecnica = st.tabs(
    ["Un departamento", "Precios por distrito", "Varios a la vez", "Qué tan confiable es"]
)

with pestana_uno:
    entrada, salida = st.columns([1, 1.7], gap="large")
    with entrada:
        distrito = st.selectbox("Distrito", distritos, index=distritos.index("Miraflores"))
        superficie = st.number_input("Superficie (m²)", 20, 600, 90, step=5)
        a, b = st.columns(2)
        habitaciones = a.number_input("Dormitorios", 1, 8, 3)
        banos = b.number_input("Baños", 1.0, 8.0, 2.0, step=0.5, format="%.1f")
        a, b = st.columns(2)
        garajes = a.number_input("Cocheras", 0, 6, 1)
        antiguedad = b.number_input("Antigüedad (años)", 0, 100, 5)
        pedido = st.number_input("Precio pedido en US$ (opcional)", 0, 10_000_000, value=None, step=5000,
                                 placeholder="Para compararlo con el rango")

    X = pd.DataFrame([{
        "distrito": distrito, "superficie_m2": float(superficie), "habitaciones": float(habitaciones),
        "banos": float(banos), "garajes": float(garajes), "antiguedad_anios": float(antiguedad),
    }])
    fila = X.iloc[0]
    opciones = {"Una cochera más": ("garajes", garajes + 1), "Un baño más": ("banos", banos + 1),
                "10 m² más": ("superficie_m2", superficie + 10), "De estreno": ("antiguedad_anios", 0)}
    if antiguedad == 0:
        opciones.pop("De estreno")
        opciones["Con 10 años"] = ("antiguedad_anios", 10)
    escenarios = pd.concat([X.assign(**{c: float(v)}) for c, v in opciones.values()], ignore_index=True)
    e, efecto, precios = valorar(motor, modificado, X, escenarios)

    with salida:
        st.markdown(
            f"Precio de oferta estimado<div class='precio'>{dolares(e.precio)}</div>"
            f"<div class='rango'>Rango habitual: <b>{dolares(e.bajo)}</b> a <b>{dolares(e.alto)}</b> "
            f"&nbsp;·&nbsp; {dolares(e.precio / superficie)} por m²</div>",
            unsafe_allow_html=True,
        )
        st.altair_chart(grafico_rango(e, pedido), width="stretch")
        if pedido:
            diferencia = (pedido / e.precio - 1) * 100
            contra = f"Pide {abs(diferencia):.0f}% {'más' if diferencia >= 0 else 'menos'} que lo estimado."
            lectura = producto.opinar(pedido, e.bajo, e.alto)
            if lectura == "dentro":
                st.success(f"**Dentro del rango.** {contra}")
            elif lectura == "encima":
                st.warning(f"**Por encima del rango.** {contra} Revisa si tiene algo que el modelo no ve: "
                           "vista, piso, acabados o áreas comunes.")
            else:
                st.warning(f"**Por debajo del rango.** {contra} Puede ser una oportunidad o un aviso con un "
                           "problema: confirma metraje, estado y documentos.")
        st.caption(
            f"Al probarlo con anuncios posteriores, {con_ajuste['cobertura_pct']:.0f} de cada 100 precios quedaron "
            "dentro del rango. Son precios anunciados, no de cierre."
        )
        avisos = producto.fuera_de_lo_visto(motor, fila)
        if avisos:
            st.warning("Hay pocos anuncios como este, así que la estimación es menos confiable. "
                       "Poco habitual: " + "; ".join(avisos) + ".")

    st.divider()
    porque, parecidos = st.columns([1, 1.25], gap="large")
    with porque:
        st.subheader("Qué mueve el precio por m²")
        st.altair_chart(grafico_aportes(efecto), width="stretch")
        st.caption("Efecto de cada característica frente al anuncio promedio. Los efectos se multiplican entre sí. "
                   "Muestran lo que aprendió el modelo, no una causa.")
    with parecidos:
        st.subheader("Anuncios parecidos")
        comparables = producto.buscar_comparables(motor, fila)
        if comparables.empty:
            st.info(f"No hay anuncios recientes en {distrito} con un tamaño similar. Prueba con otra superficie.")
        else:
            tabla = pd.DataFrame({
                "Trimestre": comparables.anio.astype(int).astype(str) + "-T" + comparables.trimestre.astype(int).astype(str),
                "Precio": comparables.precio_usd, "m²": comparables.superficie_m2, "Dorm.": comparables.habitaciones,
                "Baños": comparables.banos, "Coch.": comparables.garajes, "Años": comparables.antiguedad_anios,
            })
            st.dataframe(tabla, hide_index=True, width="stretch", column_config={
                "Precio": st.column_config.NumberColumn(format="US$ %,d"),
                "m²": st.column_config.NumberColumn(format="%.0f"),
            })
            st.caption(f"Anuncios reales en {distrito} de los últimos cuatro trimestres. La fuente no incluye dirección.")

    st.subheader("Si el departamento fuera distinto")
    for columna, nombre, precio in zip(st.columns(4), opciones, precios):
        cambio = precio - e.precio
        columna.metric(nombre, dolares(precio), f"{'-' if cambio < 0 else '+'}US$ {abs(cambio):,.0f}",
                       delta_color="off")

with pestana_mercado:
    tabla, trimestre = producto.resumen_distritos(motor)
    st.subheader(f"Precio mediano por m² en {trimestre}")
    confiables = tabla[tabla.anuncios.ge(15)]
    base = alt.Chart(confiables).encode(
        y=alt.Y("distrito:N", sort=None, title=None, axis=alt.Axis(domain=False, ticks=False, labelFontSize=13,
                                                                    labelColor=TINTA)),
        x=alt.X("usd_m2:Q", title=None, axis=None, scale=alt.Scale(domain=[0, confiables.usd_m2.max() * 1.12])),
        tooltip=[alt.Tooltip("distrito:N", title="Distrito"), alt.Tooltip("usd_m2:Q", title="US$/m²", format=",.0f"),
                 alt.Tooltip("anuncios:Q", title="Anuncios")])
    st.altair_chart(limpio(alt.layer(
        base.mark_bar(height=14, cornerRadiusEnd=4, color=VERDE),
        base.mark_text(align="left", dx=6, fontSize=12, color=TINTA).encode(text=alt.Text("usd_m2:Q", format=",.0f")),
    ), 26 * len(confiables) + 10), width="stretch")
    omitidos = sorted(set(distritos) - set(confiables.distrito))
    if omitidos:
        st.caption("Con menos de 15 anuncios en el trimestre, no se muestran: " + ", ".join(omitidos) + ".")

    st.subheader("Evolución")
    elegido = st.selectbox("Distrito a revisar", distritos, index=distritos.index("Miraflores"))
    serie = motor["mercado"].query("distrito == @elegido and anuncios >= 15").copy()
    if len(serie) < 2:
        st.info(f"{elegido} no tiene suficientes anuncios por trimestre para mostrar su evolución.")
    else:
        serie["trimestre"] = serie.periodo.map(etiqueta)
        linea = alt.Chart(serie).encode(
            x=alt.X("trimestre:O", title=None, axis=alt.Axis(labelAngle=0, labelOverlap=True)),
            y=alt.Y("usd_m2:Q", title="US$ por m²", scale=alt.Scale(zero=False, nice=True), axis=alt.Axis(tickCount=4)),
            tooltip=[alt.Tooltip("trimestre:O", title="Trimestre"), alt.Tooltip("usd_m2:Q", title="US$/m²", format=",.0f"),
                     alt.Tooltip("anuncios:Q", title="Anuncios")])
        st.altair_chart(limpio(linea.mark_line(color=VERDE, strokeWidth=2, point=alt.OverlayMarkDef(
            size=60, color=VERDE)), 260), width="stretch")
        cambio = tabla.set_index("distrito").cambio_pct.get(elegido)
        if pd.notna(cambio):
            st.write(f"En {trimestre} el precio mediano por m² de {elegido} fue {abs(cambio):.1f}% más "
                     f"{'alto' if cambio >= 0 else 'bajo'} que un año antes.")
        st.caption("Dólares corrientes. La mediana también cambia si se anuncian departamentos de otro tipo. "
                   "El eje no empieza en cero.")

with pestana_lote:
    st.subheader("Valora una lista de departamentos")
    st.write("Sube un CSV con una fila por departamento. La columna `precio_pedido` es opcional.")
    ejemplo = pd.DataFrame({
        "distrito": ["Miraflores", "Surco", "Los Olivos"], "superficie_m2": [90, 120, 75], "habitaciones": [3, 3, 3],
        "banos": [2, 2.5, 2], "garajes": [1, 2, 0], "antiguedad_anios": [5, 12, 8],
        "precio_pedido": [215000, 185000, 140000],
    })
    a, b = st.columns([2, 1], vertical_alignment="bottom")
    archivo = a.file_uploader("Archivo CSV", type="csv")
    b.download_button("Descargar plantilla", ejemplo.to_csv(index=False).encode("utf-8-sig"),
                      "plantilla_departamentos.csv", "text/csv", width="stretch")
    try:
        origen = producto.leer_csv(archivo) if archivo else ejemplo
        resultado, problemas = producto.valorar_lote(motor, origen)
    except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as error:
        st.error(f"No se pudo leer el archivo. {error}")
    else:
        if archivo is None:
            st.caption("Ejemplo con la plantilla:")
        if problemas:
            st.warning(f"{len(problemas)} fila(s) sin valorar. " + "; ".join(problemas[:5]))
        if resultado.empty:
            st.info("Ninguna fila se pudo valorar. Revisa los nombres de distrito y la superficie.")
        else:
            dinero = st.column_config.NumberColumn(format="US$ %,d")
            st.dataframe(resultado, hide_index=True, width="stretch",
                         column_config={c: dinero for c in ("precio", "bajo", "alto", "precio_pedido")})
            st.download_button("Descargar resultado", resultado.to_csv(index=False).encode("utf-8-sig"),
                               "departamentos_valorados.csv", "text/csv")

with pestana_tecnica:
    regla, crudo = metricas["regla_simple"], metricas["modelo_sin_ajuste"]
    st.subheader("Cuánto se equivoca")
    st.write(
        f"Se probó con {con_ajuste['anuncios']:,} anuncios de {metricas['prueba']['desde']} a "
        f"{metricas['prueba']['hasta']}, posteriores a los {metricas['entrenamiento']['anuncios']:,} con los que "
        f"aprendió. En la mitad de los casos el error fue menor a {con_ajuste['error_mediano_pct']:.1f}%."
    )
    st.dataframe(pd.DataFrame([
        {"Método": nombre, "Error mediano": f"{m['error_mediano_pct']:.2f}%", "Error medio": dolares(m["mae_usd"]),
         "Con error de 10% o menos": f"{m['dentro_10_pct']:.1f}%", "Desvío típico": f"{m['sesgo_mediano_pct']:+.1f}%"}
        for nombre, m in (("Mediana del distrito por m²", regla), ("Modelo", crudo),
                          ("Modelo con ajuste de mercado", con_ajuste))
    ]), hide_index=True, width="stretch")
    st.caption("Desvío típico: cuánto más altos fueron los precios reales que los estimados, en la mediana.")

    st.subheader("Por qué hay un ajuste de mercado")
    por_trimestre = pd.DataFrame([
        {"trimestre": t, "serie": nombre, "desvio": m[clave]["sesgo_mediano_pct"]}
        for t, m in metricas["por_trimestre"].items()
        for nombre, clave in (("Sin ajuste", "sin_ajuste"), ("Con ajuste", "con_ajuste"))
    ])
    color = alt.Color("serie:N", title=None, scale=alt.Scale(domain=["Sin ajuste", "Con ajuste"],
                                                              range=[TERRACOTA, VERDE]),
                      legend=alt.Legend(orient="top", labelFontSize=13))
    st.altair_chart(limpio(alt.Chart(por_trimestre).mark_line(
        strokeWidth=2, point=alt.OverlayMarkDef(size=60)).encode(
        x=alt.X("trimestre:O", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("desvio:Q", title="Desvío típico (%)", scale=alt.Scale(domainMin=0)), color=color,
        tooltip=["trimestre:O", "serie:N", alt.Tooltip("desvio:Q", title="Desvío (%)", format=".1f")]), 260),
        width="stretch")
    st.write("El modelo aprendió con anuncios hasta 2024 y no conoce la fecha, así que se queda corto cuando los "
             "precios suben. El ajuste usa solo el trimestre anterior para corregirlo.")

    with st.expander("Precisión por distrito"):
        st.dataframe(pd.DataFrame([
            {"Distrito": d, "Anuncios de prueba": m["anuncios"], "Error mediano (%)": m["error_mediano_pct"],
             "Dentro del rango (%)": m["cobertura_pct"]} for d, m in metricas["por_distrito"].items()
        ]).sort_values("Error mediano (%)"), hide_index=True, width="stretch")
    with st.expander("Cómo está hecho el modelo"):
        pesos = motor["pesos"]
        st.write(
            "Cinco modelos predicen el precio por m² y se promedian con pesos elegidos en validación: "
            f"XGBoost {pesos['w_xgb']:.0%}, CatBoost {pesos['w_cb']:.0%}, LightGBM {pesos['w_lgb']:.0%}, "
            f"Random Forest {pesos['w_rf']:.0%} y Ridge {pesos['w_rd']:.0%}. Las cifras salen de "
            "`reports/producto/metricas.json`, que se genera al entrenar."
        )
    st.markdown(
        "**Qué no sabe:** piso, vista, acabados, estado, calle exacta ni precio final de venta. "
        "No reemplaza una tasación oficial."
    )
