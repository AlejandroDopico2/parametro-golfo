"""python -m unittest discover -s evals/bpb_heldout/tools -p test_comparar_rankings.py"""
import json
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from comparar_rankings import inversiones, perdidas, puestos, puntuaciones

SCRIPT = Path(__file__).with_name("comparar_rankings.py")


class CompararTest(unittest.TestCase):
    def setUp(self):
        carpeta = tempfile.TemporaryDirectory()
        self.addCleanup(carpeta.cleanup)
        self.ruta = Path(carpeta.name)

    def resultado(self, nombre, es, ca=1, **extra):
        ruta = self.ruta / nombre
        resultados = {f"spanislm_bpb_{l}": {"bits_per_byte,none": v}
                      for l, v in zip(("es", "ca", "gl", "eu"), (es, ca, 1, 1))}
        ruta.write_text(json.dumps({"results": resultados, **extra}), encoding="utf-8")
        return ruta

    def ejecutar(self, *args):
        return subprocess.run([sys.executable, SCRIPT, *args], text=True, capture_output=True)

    def test_tres_cortes_y_ganadores_distintos_por_lengua(self):
        a = [self.resultado("am", 1, 1.2), self.resultado("ac", 1), self.resultado("ag", 1.1)]
        b = [self.resultado("bm", 1.2), self.resultado("bc", 1.1), self.resultado("bg", 1, 1.1)]
        r = self.ejecutar("--trio", "A", *a, "--trio", "B", *b)
        self.assertEqual(r.returncode, 0, r.stderr)
        global_, resto = r.stdout.split("[es]")
        self.assertIn("Mini 100% → Golfo 25% (0)", global_)
        self.assertIn("Golfo 25% → Golfo 100% (1)", global_)
        self.assertIn("Mini 100% → Golfo 100% (1)", global_)
        self.assertIn("B adelanta a A", global_)
        self.assertIn("Pérdida al elegir A en Mini: 0.02 BPB", global_)
        self.assertIn("Pérdida al elegir B en Mini: 0.1 BPB", resto.split("[ca]")[1])
        self.assertEqual(r.stdout.count("Inversiones"), 15)

    def test_solo_finales(self):
        rutas = [self.resultado(str(i), x) for i, x in enumerate([1, 0.9, 2, 0.8])]
        r = self.ejecutar("--par", "A", *rutas[:2], "--par", "B", *rutas[2:])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("25%", r.stdout)
        self.assertIn("B\t1.4\t0.92\t2\t1\t1", r.stdout)

    def test_empates_y_precision(self):
        mini = {"a": 1, "b": 1, "c": 1.00001}
        golfo = {"a": 2, "b": 1, "c": 1}
        self.assertEqual(puestos(mini), {"a": 1, "b": 1, "c": 3})
        self.assertEqual(inversiones(mini, golfo), [("a", "c")])
        self.assertEqual(perdidas(mini, golfo), {"a": 1, "b": 0})
        self.assertEqual(perdidas(golfo, mini), {"b": 0, "c": mini["c"] - 1})

    def test_pesos(self):
        self.assertEqual(puntuaciones(self.resultado("a", 1.1))["global"], Decimal("1.04"))
        self.assertEqual(puntuaciones(self.resultado("b", 1, 1.2))["global"], Decimal("1.04"))

    def test_resultados_invalidos(self):
        for valor in [None, -1, True, float("nan"), float("inf")]:
            with self.subTest(valor=valor), self.assertRaises(ValueError):
                puntuaciones(self.resultado("mal", valor))
        with self.assertRaises(ValueError):
            puntuaciones(self.resultado("parcial", 1, config={"limit": 5}))
        muestras = {"spanislm_bpb_es": {"effective": 158}}
        with self.assertRaises(ValueError):
            puntuaciones(self.resultado("incompleto", 1, **{"n-samples": muestras}))

    def test_errores_sin_tabla_parcial(self):
        a, b = self.resultado("a", 1), self.resultado("b", 2)
        for extra in [[], ["--par", "A", b, a], ["--par", "B", a, b],
                      ["--par", "B", self.ruta / "ausente", b]]:
            with self.subTest(extra=extra):
                r = self.ejecutar("--par", "A", a, b, *extra)
                self.assertEqual(r.returncode, 2)
                self.assertEqual(r.stdout, "")
                self.assertNotIn("Traceback", r.stderr)
