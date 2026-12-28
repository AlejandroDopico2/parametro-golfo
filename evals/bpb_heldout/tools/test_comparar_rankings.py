"""python -m unittest discover -s evals/bpb_heldout/tools -p test_comparar_rankings.py"""
import json
import tempfile
import unittest
from pathlib import Path

from comparar_rankings import comparar, puestos, puntuacion


class CompararTest(unittest.TestCase):
    def setUp(self):
        carpeta = tempfile.TemporaryDirectory()
        self.addCleanup(carpeta.cleanup)
        self.ruta = Path(carpeta.name)

    def resultado(self, nombre, es, limite=None):
        ruta = self.ruta / nombre
        resultados = {f"spanislm_bpb_{l}": {"bits_per_byte,none": v}
                      for l, v in zip(("es", "ca", "gl", "eu"), (es, 1, 1, 1))}
        ruta.write_text(json.dumps({"config": {"limit": limite}, "results": resultados}),
                        encoding="utf-8")
        return ruta

    def test_inversion(self):
        a = ("A", self.resultado("am", 1), self.resultado("ag", 0.9))
        b = ("B", self.resultado("bm", 2), self.resultado("bg", 0.8))
        filas = comparar([b, a])
        self.assertAlmostEqual(filas[1][1], 1.4)
        self.assertEqual([f[3:] for f in filas], [(1, 2, -1), (2, 1, 1)])

    def test_empates_sin_redondear(self):
        self.assertEqual(puestos({"a": 1, "b": 1, "c": 1.00001}), {"a": 1, "b": 1, "c": 3})

    def test_resultados_invalidos(self):
        for valor, limite in [(1, 5), (None, None), (-1, None), (float("nan"), None)]:
            with self.subTest(valor=valor), self.assertRaises(ValueError):
                puntuacion(self.resultado("mal", valor, limite))

    def test_pares_invalidos(self):
        a, b = self.resultado("a", 1), self.resultado("b", 2)
        par = ("base", a, b)
        for pares in [[par], [par, par], [par, ("otra", a, a)]]:
            with self.assertRaises(ValueError):
                comparar(pares)
