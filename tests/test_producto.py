import io
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src import producto
from src.calibracion import calibrar, evaluar_por_trimestre, resumir

ARTEFACTO = Path(__file__).resolve().parents[1] / "models" / "modelo_inmobiliario_tf1.joblib"


class CalibracionTest(unittest.TestCase):
    def test_cubre_lo_prometido_y_corrige_el_desvio(self):
        azar = np.random.default_rng(0)
        h = pd.DataFrame({"periodo": np.repeat([1, 2, 3], 4000), "modelo": 100.0})
        h["real"] = 110 * np.exp(azar.normal(0, 0.15, len(h)))
        r = resumir(evaluar_por_trimestre(h))
        self.assertEqual(r["anuncios"], 8000)
        self.assertAlmostEqual(r["cobertura_pct"], 80, delta=2)
        self.assertAlmostEqual(r["sesgo_mediano_pct"], 0, delta=1)

    def test_no_usa_el_trimestre_que_evalua(self):
        h = pd.DataFrame({"periodo": np.repeat([1, 2], 50), "modelo": 100.0, "real": np.repeat([100.0, 200.0], 50)})
        self.assertTrue((evaluar_por_trimestre(h)["ajustado"] == 100).all())

    def test_pide_datos_suficientes(self):
        with self.assertRaises(ValueError):
            calibrar(np.ones(10))

    def test_opinar(self):
        self.assertEqual([producto.opinar(p, 90, 110) for p in (89, 90, 110, 111)],
                         ["debajo", "dentro", "dentro", "encima"])


@unittest.skipUnless(ARTEFACTO.exists(), "requiere python scripts/entrenar_artefacto.py")
class ArtefactoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import joblib
        cls.motor = joblib.load(ARTEFACTO)
        cls.X = pd.DataFrame([dict(distrito="Miraflores", superficie_m2=90.0, habitaciones=3.0, banos=2.0,
                                   garajes=1.0, antiguedad_anios=5.0)])

    def test_estimacion_ordenada(self):
        e = producto.estimar(self.motor, self.X).iloc[0]
        self.assertLess(e.bajo, e.precio)
        self.assertLess(e.precio, e.alto)

    def test_los_aportes_suman_la_prediccion(self):
        from src.entrenamiento import predecir
        from src.explicacion import aportes
        base, efecto = aportes(self.motor, self.X)
        modelo = predecir(self.motor, self.X)[0] / 90
        self.assertAlmostEqual(np.expm1(base + efecto.sum()) / modelo, 1, places=3)

    def test_avisa_si_es_poco_habitual(self):
        self.assertEqual(producto.fuera_de_lo_visto(self.motor, self.X.iloc[0]), [])
        self.assertTrue(producto.fuera_de_lo_visto(self.motor, self.X.assign(superficie_m2=590.0).iloc[0]))

    def test_comparables_del_mismo_distrito(self):
        c = producto.buscar_comparables(self.motor, self.X.iloc[0])
        self.assertEqual(set(c.distrito), {"Miraflores"})
        self.assertTrue(c.superficie_m2.between(67.5, 112.5).all())

    def test_lote(self):
        lote = pd.concat([self.X.assign(precio_pedido=9e6, distrito=" miraflores "),
                          self.X.assign(distrito="Narnia", precio_pedido=1)], ignore_index=True)
        r, problemas = producto.valorar_lote(self.motor, lote)
        self.assertEqual((len(r), len(problemas)), (1, 1))
        self.assertEqual(r.lectura.iloc[0], "Por encima del rango")
        with self.assertRaisesRegex(ValueError, "superficie_m2"):
            producto.valorar_lote(self.motor, lote.drop(columns="superficie_m2"))

    def test_leer_csv(self):
        self.assertEqual(list(producto.leer_csv(io.BytesIO(b"a;b\n1,5;2\n")).columns), ["a", "b"])
        with self.assertRaisesRegex(ValueError, "vac"):
            producto.leer_csv(io.BytesIO(b" \n"))


if __name__ == "__main__":
    unittest.main()
