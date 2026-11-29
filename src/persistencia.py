"""Representaciones de modelos portables para serializar el bundle."""
import numpy as np


class LightGBMSerializado:
    """Evalúa el árbol volcado de LightGBM sin guardar un handle C++ nativo."""

    def __init__(self, modelo_volcado):
        self.modelo_volcado = modelo_volcado

    def predict(self, X):
        matriz = np.asarray(X, dtype=np.float64)
        if matriz.ndim == 1:
            matriz = matriz.reshape(1, -1)
        n_caracteristicas = int(self.modelo_volcado["max_feature_idx"]) + 1
        if matriz.ndim != 2 or matriz.shape[1] != n_caracteristicas:
            raise ValueError(
                f"LightGBM esperaba {n_caracteristicas} características y recibió {matriz.shape}."
            )

        predicciones = np.zeros(matriz.shape[0], dtype=np.float64)
        for indice_fila, fila in enumerate(matriz):
            total = 0.0
            for arbol in self.modelo_volcado["tree_info"]:
                nodo = arbol["tree_structure"]
                while "leaf_value" not in nodo:
                    valor = fila[int(nodo["split_feature"])]
                    if np.isnan(valor):
                        ir_izquierda = bool(nodo["default_left"])
                    else:
                        tipo_decision = nodo["decision_type"]
                        if tipo_decision != "<=":
                            raise ValueError(
                                f"Tipo de división LightGBM no soportado: {tipo_decision}."
                            )
                        ir_izquierda = valor <= float(nodo["threshold"])
                    nodo = nodo["left_child"] if ir_izquierda else nodo["right_child"]
                total += float(nodo["leaf_value"])
            predicciones[indice_fila] = total
        return predicciones

    def __getstate__(self):
        return {"modelo_volcado": self.modelo_volcado}

    def __setstate__(self, estado):
        self.modelo_volcado = estado["modelo_volcado"]
