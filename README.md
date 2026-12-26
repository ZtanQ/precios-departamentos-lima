# Tasador de departamentos en Lima

Estima a cuánto se anunciaría un departamento en Lima, da un rango y dice si un precio pedido está dentro de lo que muestra el mercado.

![Estimación de un departamento en Miraflores con su rango, anuncios parecidos y escenarios](docs/capturas/estimacion.png)

## El problema

Los departamentos suelen anunciarse con una regla simple: el precio por m² del distrito multiplicado por el metraje. Esa regla se equivoca en más de 15% la mitad de las veces, porque ignora cocheras, antigüedad y distribución.

**Para quién:** corredores que ponen precio a un anuncio, compradores que quieren saber si piden demasiado y equipos que revisan muchos inmuebles.

## Qué permite hacer

- **Estimar un precio con rango.** El rango está calibrado: contuvo 79 de cada 100 precios reales al probarlo.
- **Revisar un precio pedido.** Indica si está debajo, dentro o encima del rango.
- **Ver anuncios parecidos** del mismo distrito y del último año.
- **Entender el precio.** Muestra cuánto suma o resta cada característica.
- **Valorar una lista.** Sube un CSV y descarga el resultado.
- **Comparar distritos** y su evolución por trimestre.

La aplicación avisa cuando el departamento es poco habitual y la estimación es menos confiable.

## Resultados

Probado con 12,119 anuncios de 2025-T1 a 2026-T1, posteriores a los 28,117 con los que aprendió.

| Método | Error mediano | Error medio | Con error de 10% o menos |
| --- | --- | --- | --- |
| Mediana del distrito por m² | 15.32% | US$ 30,193 | 33.1% |
| Modelo | 10.89% | US$ 22,889 | 46.5% |
| **Modelo con ajuste de mercado** | **10.43%** | **US$ 22,246** | **48.2%** |

Las cifras salen de [`reports/producto/metricas.json`](reports/producto/metricas.json), que se genera al entrenar.

**Rango.** La primera versión mostraba ±10.9%, que era el error mediano: solo contenía 49% de los precios reales. Ahora el rango se calcula con los errores del trimestre anterior y contiene 79.2%, con un objetivo de 80%.

**Ajuste de mercado.** El modelo aprendió con anuncios hasta 2024 y no conoce la fecha. Sus estimaciones se quedaban cada vez más cortas: 0.9% a inicios de 2025 y 8.5% a inicios de 2026. El ajuste usa solo el trimestre anterior y lo baja a 2.9%.

![Desvío del modelo por trimestre, con y sin ajuste](docs/capturas/confiabilidad.png)

## Límites

- Son precios anunciados, no de cierre.
- No conoce piso, vista, acabados, estado ni calle.
- Falla más donde hay pocos anuncios o mucha variedad, como Carabayllo y Cercado de Lima.
- Los datos llegan hasta 2026-T1. Para seguir vigente necesita anuncios nuevos.
- La prueba excluye 50 anuncios con precios extremos para su distrito (0.4%).
- No reemplaza una tasación oficial.

## Cómo ejecutarlo

Requiere Python 3.12 o superior. El modelo ya viene incluido.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux o Mac
pip install -r requirements.txt
streamlit run app.py
```

Pruebas: `python -m unittest discover -s tests`

Para entrenar de nuevo y actualizar las cifras: `python scripts/entrenar_artefacto.py`. Para los cuadernos, instala `requirements-analisis.txt`.

Con Docker:

```bash
docker build -t tasador-lima .
docker run -p 8501:8501 tasador-lima
```

## Cómo está hecho

```
data/raw (BCRP) -> src/preparacion, src/validacion    limpieza y separación por fecha
                -> src/entrenamiento                  grupos, características y cinco modelos
                -> src/calibracion                    ajuste de mercado y rango
                -> models/*.joblib                    lo único que lee la aplicación
app.py          -> src/producto, src/explicacion      estimar, comparar, explicar
```

Cinco modelos (XGBoost, CatBoost, LightGBM, Random Forest y Ridge) predicen el precio por m² y se promedian con pesos elegidos con Optuna. La explicación suma los valores SHAP de los cinco con esos mismos pesos.

**Tecnologías:** Python, pandas, scikit-learn, XGBoost, CatBoost, LightGBM, SHAP, Streamlit, Altair, Docker.

**Datos:** Banco Central de Reserva del Perú, 119,980 anuncios de venta. La auditoría de limpieza está en [`reports/auditoria_preparacion`](reports/auditoria_preparacion).

## Equipo

Proyecto del curso Data Mining Tools, UPC, 2026.

- **Gabriel Alonso Reyna Alvarado:** agrupamiento con K-Means y evaluación de submercados.
- **Guido Yair Abel Jeri Saldaña:** interpretabilidad con SHAP y diagnóstico de errores.
- **José Guillermo Melgar Puertas:** separación temporal, Optuna y calibración del ensamble.
- **Piero Marcos Contreras Albornoz:** aplicación en Streamlit y documentación.

Después del curso, Gabriel agregó por su cuenta el rango calibrado, el ajuste de mercado, la explicación por característica y la aplicación actual.

El detalle académico está en [`docs/README_academico.md`](docs/README_academico.md) y en `reports/`.
