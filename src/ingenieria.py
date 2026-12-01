"""Módulo de ingeniería de características y clustering inmobiliario para el TF1.

Implementa:
1. Selección y justificación sistemática del número de clusters (k) mediante:
   - Método del Codo (Inercia intra-cluster / WCSS).
   - Coeficiente de Silueta (Silhouette Score).
   - Índice de Davies-Bouldin.
2. Estimador scikit-learn compatible (ClusteringArquetiposDepartamento) que:
   - Aprende exclusivamente con las variables físicas intrínsecas de los departamentos
     en el conjunto de entrenamiento (CERO Target Leakage: no utiliza precio ni variables derivadas de precio).
   - Descubre arquetipos constructivos de vivienda en Lima Metropolitana (Familiar Estándar,
     Urbano Compacto, Residencial Antiguo, Amplio / Premium).
3. Estimador scikit-learn compatible (GeneradorCaracteristicasInmobiliarias):
   - Ratios de habitabilidad (baños/hab, m2/hab, ratio_sup_distrital, tipología).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score


class ClusteringArquetiposDepartamento(BaseEstimator, TransformerMixin):
    """Segmentación no supervisada de departamentos en arquetipos constructivos de vivienda.
    
    Aprende en fit() la geometría y atributos físicos de los departamentos a partir de los datos
    de entrenamiento utilizando exclusivamente variables físicas intrínsecas:
    - superficie_m2
    - habitaciones
    - banos
    - garajes
    - antiguedad_anios
    
    Garantiza CERO Target Leakage: ninguna variable de precio o derivada del target interviene
    en el agrupamiento ni en la transformación.
    """
    
    FEATURES_FISICAS = ["superficie_m2", "habitaciones", "banos", "garajes", "antiguedad_anios"]
    
    def __init__(self, n_clusters=4, random_state: int = 42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.kmeans = None
        self.medianas_imputacion_ = None
        self.perfil_clusters_ = None
        self.evaluacion_k_ = {}
        self.k_seleccionado_ = None
        self.nombres_arquetipos_ = {
            0: "Residencial_Antiguo",
            1: "Urbano_Compacto",
            2: "Familiar_Estandar",
            3: "Amplio_Premium"
        }

    def _preparar_matriz(self, X: pd.DataFrame, es_fit: bool = False) -> np.ndarray:
        df_sub = X[self.FEATURES_FISICAS].copy()
        if es_fit:
            self.medianas_imputacion_ = df_sub.median().to_dict()
        df_sub = df_sub.fillna(self.medianas_imputacion_)
        return df_sub.values

    def fit(self, X: pd.DataFrame, y=None):
        X_mat = self._preparar_matriz(X, es_fit=True)
        X_scaled = self.scaler.fit_transform(X_mat)
        
        n_muestras = len(X_scaled)
        max_k_posible = min(7, n_muestras - 1)
        
        if self.n_clusters == "auto":
            mejor_k = 4
            mejor_sil = -1.0
            idx_sample = np.random.RandomState(self.random_state).choice(
                n_muestras, min(5000, n_muestras), replace=False
            )
            for k in range(2, max_k_posible + 1):
                km_eval = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
                labels_eval = km_eval.fit_predict(X_scaled)
                sil = silhouette_score(X_scaled[idx_sample], labels_eval[idx_sample])
                db = davies_bouldin_score(X_scaled[idx_sample], labels_eval[idx_sample])
                self.evaluacion_k_[k] = {
                    "inercia": km_eval.inertia_,
                    "silhouette": sil,
                    "davies_bouldin": db
                }
                if sil > mejor_sil and k >= 3:
                    mejor_sil = sil
                    mejor_k = k
            self.k_seleccionado_ = mejor_k
        else:
            self.k_seleccionado_ = min(int(self.n_clusters), max_k_posible)
            idx_sample = np.random.RandomState(self.random_state).choice(
                n_muestras, min(5000, n_muestras), replace=False
            )
            for k in range(2, max_k_posible + 1):
                km_eval = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
                labels_eval = km_eval.fit_predict(X_scaled)
                self.evaluacion_k_[k] = {
                    "inercia": km_eval.inertia_,
                    "silhouette": silhouette_score(X_scaled[idx_sample], labels_eval[idx_sample]),
                    "davies_bouldin": davies_bouldin_score(X_scaled[idx_sample], labels_eval[idx_sample])
                }
                
        self.kmeans = KMeans(n_clusters=self.k_seleccionado_, random_state=self.random_state, n_init=20)
        self.kmeans.fit(X_scaled)
        
        # Mapeo semántico de clusters por perfil de tamaño / antigüedad
        labels_train = self.kmeans.labels_
        df_perfil = pd.DataFrame(X_mat, columns=self.FEATURES_FISICAS)
        df_perfil["cluster_raw"] = labels_train
        
        # Identificar arquetipos según mediana de antigüedad y superficie
        # Cluster con antigüedad mediana > 20 -> Residencial Antiguo
        # De los restantes: menor superficie -> Urbano Compacto, media -> Familiar Estándar, mayor -> Amplio Premium
        res_med = df_perfil.groupby("cluster_raw")[self.FEATURES_FISICAS].median()
        mapa_semantico = {}
        c_antiguo = res_med["antiguedad_anios"].idxmax()
        mapa_semantico[c_antiguo] = "Residencial_Antiguo"
        
        restantes = [c for c in range(self.k_seleccionado_) if c != c_antiguo]
        orden_sup = res_med.loc[restantes, "superficie_m2"].sort_values().index.tolist()
        
        nombres_resto = ["Urbano_Compacto", "Familiar_Estandar", "Amplio_Premium"]
        for i, c_idx in enumerate(orden_sup):
            nombre = nombres_resto[i] if i < len(nombres_resto) else f"Arquetipo_{i+1}"
            mapa_semantico[c_idx] = nombre
            
        self.mapa_semantico_ = mapa_semantico
        df_perfil["arquetipo"] = df_perfil["cluster_raw"].map(self.mapa_semantico_)
        self.perfil_clusters_ = df_perfil.groupby("arquetipo")[self.FEATURES_FISICAS].agg(["median", "mean", "count"])
        
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()
        X_mat = self._preparar_matriz(X_out, es_fit=False)
        X_scaled = self.scaler.transform(X_mat)
        
        clusters_raw = self.kmeans.predict(X_scaled)
        X_out["cluster_arquetipo"] = pd.Series(clusters_raw, index=X_out.index).map(
            self.mapa_semantico_
        ).fillna("Familiar_Estandar")
        
        # Alias retrocompatible para pipelines que esperen submercado_cluster
        X_out["submercado_cluster"] = X_out["cluster_arquetipo"]
        
        return X_out


# Alias retrocompatible
ClusteringSubmercado = ClusteringArquetiposDepartamento


class GeneradorCaracteristicasInmobiliarias(BaseEstimator, TransformerMixin):
    """Generador de características de ingeniería inmobiliaria con CERO data leakage."""
    
    def __init__(self):
        self.medianas_sup_distrito_ = {}
        self.mediana_sup_global_ = 85.0

    def fit(self, X: pd.DataFrame, y=None):
        df = X.copy()
        self.mediana_sup_global_ = float(df["superficie_m2"].median())
        self.medianas_sup_distrito_ = df.groupby("distrito")["superficie_m2"].median().to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df_out = X.copy()
        
        habs = np.maximum(df_out["habitaciones"].fillna(1), 1)
        banos = df_out["banos"].fillna(1)
        superficie = np.maximum(df_out["superficie_m2"].fillna(self.mediana_sup_global_), 10)
        
        df_out["ratio_banos_habitacion"] = banos / habs
        df_out["m2_por_habitacion"] = superficie / habs
        
        condiciones = [
            (superficie <= 45) & (habs <= 1),
            (superficie <= 110) & (habs <= 3),
            (superficie <= 180),
            (superficie > 180)
        ]
        etiquetas = [
            'Estudio_Compacto',
            'Familiar_Estandar',
            'Familiar_Amplio',
            'Premium_Penthouse'
        ]
        df_out["tipologia"] = np.select(condiciones, etiquetas, default='Familiar_Estandar')
        
        med_dist = df_out["distrito"].map(self.medianas_sup_distrito_).fillna(self.mediana_sup_global_)
        df_out["ratio_sup_distrital"] = superficie / med_dist
        
        return df_out


def generar_features_ingenieria(df: pd.DataFrame, generador: GeneradorCaracteristicasInmobiliarias = None) -> pd.DataFrame:
    if generador is None:
        gen = GeneradorCaracteristicasInmobiliarias().fit(df)
        return gen.transform(df)
    return generador.transform(df)
