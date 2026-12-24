# Estimación y Tasación Inteligente de Departamentos en Lima Metropolitana

Proyecto Integrador de Data Science – **Trabajo Final (TF1)**  
Curso: **Data Mining Tools (CC209)**, UPC, 2026.  
Docente: **Carlos Fernando Montoya Cubas**

---

## 1. Resumen Ejecutivo y Problema

En Lima Metropolitana, los departamentos se anuncian en dólares y su precio de oferta se fija tradicionalmente mediante reglas heurísticas del mercado inmobiliario (mediana de US$/m² del distrito × metraje).

Este proyecto desarrolla una **solución de Data Science de extremo a extremo** para estimar el precio de lista de un departamento residencial a partir de sus atributos físicos y su localización espacial.

### Evolución Metodológica del TP1 al TF1
Frente al Trabajo Parcial (TP1), el Trabajo Final (TF1) implementa cuatro saltos metodológicos sustanciales:
1. **Modelado del Precio Unitario:** En lugar de predecir directamente el precio total (`precio_usd`), los modelos estiman el **precio unitario por metro cuadrado** (`precio_m2 = precio_usd / superficie_m2`) y reconstruyen el precio total en dólares. Esto desacopla el efecto del tamaño y estabiliza la varianza residual a lo largo de todas las tipologías.
2. **Técnica de la 2da Mitad del Curso:** Incorporación de **Clustering de Arquetipos Constructivos** ($K$-Means, $k=4$ sobre atributos físicos sin usar el precio + proyección PCA 2D) e ingeniería de habitabilidad (`m2_por_habitacion`, `ratio_banos_habitacion`, `tipologia`, `ratio_sup_distrital`).
3. **Experimentación Sistemática con Optuna:** Partición triple *out-of-time* (corte ~70/30: Train Selección 2022-T1–2024-T2, Val 2024-T3/T4, Prueba ciega 2025-T1–2026-T1) y optimización bayesiana de un **Ensamble Ponderado** (XGBoost 58.4%, CatBoost 18.0%, LightGBM 12.8%, Random Forest 8.5%, Ridge 2.3%).
4. **Despliegue Funcional con Interpretabilidad:** Aplicación web interactiva en **Streamlit** (`app.py`) conectada al pipeline serializado en `.joblib`, con simulador de sensibilidad, rangos comerciales de tolerancia ($\pm 10.9\%$) y explicaciones locales **TreeSHAP (Waterfall plot)** por departamento cotizado.

---

## 2. Resultados Experimentales en Prueba Ciega Temporal (2025–2026, $N=12,119$)

Evaluación cronológica sobre 12,119 anuncios filtrados (2025-T1 a 2026-T1), tras reentrenar con 28,117 registros (2022–2024).

| Modelo / Enfoque | MAE (US$) | RMSE (US$) | MedAPE | % Error $\le 10\%$ |
| :--- | :---: | :---: | :---: | :---: |
| **Dummy (Mediana)** | \$55,199 | \$73,730 | 28.21% | 17.58% |
| **Regla de Mercado (Tasador)** | \$30,193 | \$40,499 | 15.32% | 33.10% |
| **Ridge Regressor (sobre m²)** | \$24,845 | \$34,563 | 12.25% | 41.99% |
| **Random Forest (sobre m²)** | \$24,029 | \$33,957 | 11.56% | 44.25% |
| **CatBoost Optimizado (sobre m²)** | \$23,011 | \$32,693 | 11.00% | 46.22% |
| **LightGBM (sobre m²)** | \$23,031 | \$32,715 | 10.95% | 46.21% |
| **XGBoost (sobre m²)** | \$22,948 | \$32,667 | 10.93% | 46.46% |
| **Ensamble Ponderado TF1 (Ganador)** | **\$22,889** | **\$32,552** | **10.89%** | **46.55%** |

*El Ensamble Ponderado bate con holgura a la regla tradicional del mercado inmobiliario (reducción de 4.43 puntos en MedAPE) y logra que el 46.55% de las tasaciones presenten un error $\le 10\%$.*

---

## 3. Matriz de Decisiones de Herramientas

| Necesidad | Herramienta Elegida | Alternativa Considerada | Justificación Técnica de la Elección |
| :--- | :--- | :--- | :--- |
| **Pipeline & Preprocesamiento** | `scikit-learn` (`Pipeline`, `ColumnTransformer`) | Limpieza manual con pandas | Asegura que imputación, escalado robusto y codificación se ajusten exclusivamente con el conjunto de entrenamiento, previniendo fuga de datos. |
| **Técnica 2da Mitad** | `K-Means Clustering` ($k=4$) + PCA | Redes Neuronales Profundas (MLP) | Agrupa departamentos por sus atributos físicos en 4 arquetipos interpretables (*Urbano Compacto*, *Familiar Estándar*, *Residencial Antiguo*, *Amplio / Premium*) sin fuga del target. |
| **Optimización de Hiperparámetros** | `Optuna` | `GridSearchCV` / `RandomizedSearchCV` | Optimización bayesiana con TPE; converge más rápido a hiperparámetros óptimos y permite calibrar los pesos del ensamble sobre validación temporal. |
| **Modelos del Ensamble** | CatBoost + Random Forest + Ridge + LightGBM + XGBoost | Modelos individuales aislados | La combinación de gradiente boosted, árboles no lineales y regularización lineal $L_2$ reduce el sesgo y la varianza, batiendo a cualquier estimador individual. |
| **Interpretabilidad** | `TreeSHAP` (`TreeExplainer`) | Permutation Feature Importance | Fundamentada en valores Shapley de teoría de juegos; explica la salida de CatBoost en la escala del modelo y genera explicaciones locales (*waterfall plots*) para cada departamento. |
| **Despliegue Funcional** | `Streamlit` | FastAPI + React | Permite desarrollar una interfaz interactiva y visual en Python para la demostración en vivo de 12 minutos requerida en la sustentación oral. |

---

## 4. Estructura del Repositorio

```
precios-departamentos-lima/
├── data/
│   ├── raw/precios_venta_bcrp_2026_1.parquet   # Datos oficiales BCRP (119,980 anuncios)
│   └── processed/base_modelado.parquet         # Base 2022-2026 (generada localmente)
├── models/
│   └── .gitkeep                              # Directorio para el artefacto local de Streamlit
├── notebooks/                                  # Análisis exploratorio y prototipos
│   ├── 01_problema_y_datos.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preparacion_y_modelos.ipynb
│   ├── valoracion_inmobiliaria.ipynb           # Notebook Consolidado TP1
│   └── valoracion_inmobiliaria_tf1.ipynb       # NOTEBOOK CONSOLIDADO FINAL DEL TF1 (Ejecutado)
├── src/
│   ├── config.py                               # Rutas, constantes y particiones
│   ├── datos.py                                # Carga única de datos
│   ├── limpieza.py                             # Deduplicación y tratamiento IQR
│   ├── ingenieria.py                           # ClusteringArquetiposDepartamento y ratios de habitabilidad
│   ├── validacion.py                           # Protocolo de partición temporal
│   ├── baseline.py                             # Estimador ReglaMercadoM2
│   ├── metricas.py                             # Cálculo de MAE, RMSE, MedAPE, MAPE
│   └── modelos.py                              # Definición de EnsamblePonderadoPrecioM2
├── scripts/
│   ├── diagnosticar_datos.py
│   ├── auditar_preparacion.py
│   ├── convertir_excel_a_parquet.py
│   ├── preparar_datos_actuales.py
│   └── preparar_validacion_temporal.py
├── reports/
│   ├── Entrega TF/                             # Informe_TF1.tex, Presentacion_TF1.pptx y figuras finales
│   ├── report.tex                              # Informe escrito original del TP1
│   └── validacion_temporal/                    # Resumen de particiones y cobertura distrital/trimestral
├── app.py                                      # APLICACIÓN INTERACTIVA EN STREAMLIT
├── requirements.txt                            # Dependencias fijadas del proyecto
└── README.md
```

---

## 5. Instalación y Ejecución Rápida

### Requisitos Previos
* Python 3.12, versión de referencia del proyecto.

```bash
# 1. Clonar el repositorio
git clone <URL-del-repositorio>
cd precios-departamentos-lima

# 2. Crear y activar entorno virtual
python -m venv .venv
source .venv/bin/activate       # En Linux/Mac
# .venv\Scripts\activate        # En Windows

# 3. Instalar dependencias
pip install -r requirements.txt
```

### Preparación y análisis del TF1

```bash
python -m unittest discover -s tests
python scripts/preparar_validacion_temporal.py
python -m jupyter notebook notebooks/valoracion_inmobiliaria_tf1.ipynb
```

El script de preparación genera la base local y el resumen de sus particiones.
Usa el entorno del proyecto como kernel del notebook (`notebooks/valoracion_inmobiliaria_tf1.ipynb`),
el cual ejecuta de principio a fin todo el entrenamiento, optimización con Optuna,
interpretación con TreeSHAP y diagnóstico de errores en memoria.

### Iniciar la aplicación web

Genera el artefacto `models/modelo_inmobiliario_tf1.joblib` (si aún no existe localmente) y lanza Streamlit:

```bash
python scripts/entrenar_artefacto.py
./.venv/bin/streamlit run app.py
```

Abrir `http://localhost:8501` para ingresar las características de un departamento
y consultar la estimación del precio de oferta, el simulador de sensibilidad y la explicación SHAP.

#### Opción alternativa con Docker

Para ejecutar la aplicación sin configurar un entorno local de Python (el build entrena y empaqueta el artefacto `.joblib` automáticamente):

```bash
docker build -t tasador-lima .
docker run -p 8501:8501 tasador-lima
```

---


## 6. Equipo y Roles

| Integrante | Rol en el Trabajo Final (TF1) |
| :--- | :--- |
| **Gabriel Alonzo Reyna Alvarado** | Formulación de técnica adicional (K-Means Clustering), matriz de decisiones y evaluación de submercados. |
| **Guido Yair Abel Jeri Saldaña** | Interpretabilidad con TreeSHAP (global/local) y diagnóstico sistemático de casos extremos de error. |
| **José Guillermo Melgar Puertas** | Protocolo de partición temporal out-of-time, optimización con Optuna y calibración del Ensamble Ponderado. |
| **Piero Marcos Contreras Albornoz** | Desarrollo de la aplicación interactiva en Streamlit, serialización del pipeline y documentación final en LaTeX. |
