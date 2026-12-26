import json
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ARTEFACTO = RAIZ / "models" / "modelo_inmobiliario_tf1.joblib"


@unittest.skipUnless(ARTEFACTO.exists(), "requiere python scripts/entrenar_artefacto.py")
class AppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from streamlit.testing.v1 import AppTest as Pantalla
        cls.app = Pantalla.from_file(str(RAIZ / "app.py"), default_timeout=120).run()

    def campo(self, etiqueta):
        return next(c for c in self.app.number_input if c.label.startswith(etiqueta))

    def precio(self):
        return next(m.value for m in self.app.markdown if "class='precio'" in m.value)

    def test_abre_sin_errores(self):
        self.assertEqual(len(self.app.exception), 0)
        self.assertEqual(len(self.app.error), 0)

    def test_revisa_un_precio_pedido(self):
        self.campo("Precio pedido").set_value(900_000).run()
        self.assertTrue(any("Por encima del rango" in a.value for a in self.app.warning))
        self.campo("Precio pedido").set_value(None).run()
        self.assertFalse(any("Por encima del rango" in a.value for a in self.app.warning))

    def test_cambia_con_cada_dato(self):
        antes = self.precio()
        self.campo("Superficie").set_value(140).run()
        self.assertNotEqual(self.precio(), antes)
        self.campo("Superficie").set_value(90).run()
        self.assertEqual(self.precio(), antes)

    def test_todos_los_distritos(self):
        distrito = self.app.selectbox[0]
        for nombre in distrito.options:
            with self.subTest(nombre):
                self.app.selectbox[0].set_value(nombre).run()
                self.assertEqual(len(self.app.exception), 0)
        self.app.selectbox[0].set_value("Miraflores").run()

    def test_las_cifras_publicadas_son_las_del_modelo(self):
        import joblib
        publicadas = json.loads((RAIZ / "reports" / "producto" / "metricas.json").read_text(encoding="utf-8"))
        self.assertEqual(joblib.load(ARTEFACTO)["metricas"], publicadas)


if __name__ == "__main__":
    unittest.main()
