"""python -m unittest discover -s evals/bpb_heldout/tools -p test_comparar_rankings.py"""
import json
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

from comparar_rankings import MANIFIESTO, inversiones, leer_resultado, perdidas, puestos

SCRIPT = Path(__file__).with_name("comparar_rankings.py")


class CompararTest(unittest.TestCase):
    def setUp(self):
        carpeta = tempfile.TemporaryDirectory()
        self.addCleanup(carpeta.cleanup)
        self.ruta = Path(carpeta.name)
        self.examen = json.loads(MANIFIESTO.read_text(encoding="utf-8"))
        self.datos = {
            "config": {"model_args": {"prefix_token_id": 1}},
            "results": {},
            "versions": {},
            "n-samples": {},
        }
        for idioma, total in {"es": 159, "ca": 117, "gl": 138, "eu": 186}.items():
            tarea = f"spanislm_bpb_{idioma}"
            self.datos["versions"][tarea] = 1.2
            self.datos["n-samples"][tarea] = {"original": total, "effective": total}
            self.datos["results"][tarea] = {"bits_per_byte,none": 1}

    def guardar(self, nombre, datos):
        ruta = self.ruta / nombre
        ruta.write_text(json.dumps(datos), encoding="utf-8")
        return ruta

    def resultado(self, nombre, es, ca=1):
        datos = deepcopy(self.datos)
        datos["results"]["spanislm_bpb_es"]["bits_per_byte,none"] = es
        datos["results"]["spanislm_bpb_ca"]["bits_per_byte,none"] = ca
        return self.guardar(nombre, datos)

    def leer(self):
        return leer_resultado(self.guardar("prueba.json", self.datos), self.examen)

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

    def test_referencia_con_prefijo_en_texto(self):
        self.datos["config"]["model_args"] = "pretrained=modelo,prefix_token_id=1,dtype=auto"
        valores = (1.0491, 1.1735, 1.2297, 1.3424)
        for resultado, valor in zip(self.datos["results"].values(), valores, strict=True):
            resultado["bits_per_byte,none"] = valor
        self.assertEqual(self.leer()["global"], Decimal("1.16876"))

    def test_prefijo_invalido_o_ambiguo(self):
        for argumento in (None, {}, {"prefix_token_id": True}, {"prefix_token_id": 1.0},
                          "prefix_token_id=0", "pretrained=prefix_token_id=1",
                          "prefix_token_id=1,prefix_token_id=0"):
            self.datos["config"]["model_args"] = argumento
            with self.subTest(argumento=argumento), self.assertRaisesRegex(ValueError, "prefix"):
                self.leer()

    def test_version_distinta(self):
        self.datos["versions"]["spanislm_bpb_gl"] = "1.1"
        with self.assertRaisesRegex(ValueError, "spanislm_bpb_gl"):
            self.leer()

    def test_recuentos_incorrectos(self):
        for campo in ("original", "effective"):
            with self.subTest(campo=campo), self.assertRaisesRegex(ValueError, "spanislm_bpb_ca"):
                self.datos["n-samples"]["spanislm_bpb_ca"][campo] = 116
                self.leer()
            self.datos["n-samples"]["spanislm_bpb_ca"][campo] = 117

    def test_resultado_incompleto(self):
        for campo in ("config", "versions", "n-samples", "results"):
            valor = self.datos.pop(campo)
            with self.subTest(campo=campo), self.assertRaisesRegex(ValueError, campo):
                self.leer()
            self.datos[campo] = valor

    def test_evaluacion_parcial(self):
        self.datos["config"]["limit"] = 5
        with self.assertRaisesRegex(ValueError, "--limit"):
            self.leer()

    def test_bpb_invalido(self):
        for valor in [None, -1, True, "1.0", float("nan"), float("inf")]:
            self.datos["results"]["spanislm_bpb_eu"]["bits_per_byte,none"] = valor
            with self.subTest(valor=valor), self.assertRaisesRegex(ValueError, "BPB"):
                self.leer()

    def test_errores_sin_tabla_parcial(self):
        a, b = self.resultado("a", 1), self.resultado("b", 2)
        c = self.resultado("c", 1)
        self.datos.pop("versions")
        invalido = self.guardar("invalido", self.datos)
        casos = [
            [],
            ["--par", "A", b, a],
            ["--par", "B", a, b],
            ["--par", "B", c, invalido],
            ["--par", "B", self.ruta / "ausente", b],
        ]
        for extra in casos:
            with self.subTest(extra=extra):
                r = self.ejecutar("--par", "A", a, b, *extra)
                self.assertEqual(r.returncode, 2)
                self.assertEqual(r.stdout, "")
                self.assertNotIn("Traceback", r.stderr)
