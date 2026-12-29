"""Pruebas de los comandos de evaluación con datos temporales."""
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

TOOLS = Path(__file__).resolve().parents[1] / "evals/bpb_heldout/tools"
DOCS = {"es": 159, "ca": 117, "gl": 138, "eu": 186}


def run_tool(name, *args):
    return subprocess.run([sys.executable, TOOLS / name, *args], capture_output=True,
                          encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})


class BPB(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "results_test.json"
        config = {"limit": None, "model_args": {"prefix_token_id": 1}}
        self.data = {"config": config, "results": {}, "versions": {}, "n-samples": {}}
        for (lang, count), score in zip(DOCS.items(), (1.0491, 1.1735, 1.2297, 1.3424)):
            task = f"spanislm_bpb_{lang}"
            self.data["versions"][task] = 1.2
            self.data["n-samples"][task] = {"original": count, "effective": count}
            self.data["results"][task] = {"bits_per_byte,none": score}

    def score(self, path=None):
        self.path.write_text(json.dumps(self.data), encoding="utf-8")
        return run_tool("bpb_ponderado.py", path or self.path)

    def reject(self, reason):
        result = self.score()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(reason, result.stderr)
        self.assertEqual(result.stdout, "")

    def test_referencia_completa(self):
        result = self.score(self.path.parent)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ponderado: 1.1688", result.stdout)

    def test_prefijo_ausente(self):
        del self.data["config"]["model_args"]
        self.reject("prefix_token_id=1")
        self.data["config"]["model_args"] = {"pretrained": "modelo"}
        self.reject("prefix_token_id=1")

    def test_prefijo_invalido(self):
        for value in (0, 2, None, True, 1.0):
            with self.subTest(value=value):
                self.data["config"]["model_args"] = {"prefix_token_id": value}
                self.reject("prefix_token_id=1")

    def test_prefijo_en_argumentos_de_texto(self):
        self.data["config"]["model_args"] = "pretrained=modelo,prefix_token_id=1,dtype=auto"
        result = self.score()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ponderado: 1.1688", result.stdout)
        for args in ("pretrained=prefix_token_id=1", "prefix_token_id=10", "prefix_token_id=1,prefix_token_id=0"):
            with self.subTest(args=args):
                self.data["config"]["model_args"] = args
                self.reject("prefix_token_id=1")

    def test_limit(self):
        self.data["config"]["limit"] = 2
        self.reject("--limit")

    def test_samples_sin_limit(self):
        for counts in self.data["n-samples"].values():
            counts["effective"] = 1
        self.reject("spanislm_bpb_es")

    def test_sin_recuentos(self):
        del self.data["n-samples"]
        self.reject("spanislm_bpb_es")

    def test_recuento_original_y_version(self):
        task = "spanislm_bpb_gl"
        self.data["n-samples"][task]["original"] = 147
        self.reject(task)
        self.data["n-samples"][task]["original"] = 138
        self.data["versions"][task] = "1.1"
        self.reject(task)

    def test_metrica_invalida_o_ausente(self):
        task = "spanislm_bpb_eu"
        for score in (-1, float("nan"), float("inf"), True, None, "1.0"):
            with self.subTest(score=score):
                self.data["results"][task]["bits_per_byte,none"] = score
                self.reject(task)
        self.data["results"][task].clear()
        self.reject(task)

    def test_carpeta_ambigua(self):
        (self.path.parent / "results_otro.json").write_text("{}", encoding="utf-8")
        self.assertNotEqual(self.score(self.path.parent).returncode, 0)
        self.assertEqual(self.score().returncode, 0)


class Contaminacion(unittest.TestCase):
    text = "uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "informe.json"
        self.corpus = self.root / "corpus"
        self.corpus.mkdir()
        for lang in DOCS:
            doc = json.dumps({"id": lang, "text": self.text})
            (self.root / f"bpb_{lang}.jsonl").write_text(doc, encoding="utf-8")

    def check_corpus(self, layout="plano"):
        return run_tool("check_bpb_contamination.py", "--corpus", self.corpus, "--layout", layout,
                        "--heldout", self.root, "--out", self.out)

    def reject(self, reason):
        result = self.check_corpus()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(reason, result.stderr)
        self.assertFalse(self.out.exists())

    def test_vacio_incompleto_y_sin_texto(self):
        self.reject("es, ca, gl, eu")
        for lang in ("es", "ca", "gl"):
            (self.corpus / f"{lang}.txt").write_text(self.text, encoding="utf-8")
        self.reject("eu")
        (self.corpus / "eu.txt").write_text("  \n", encoding="utf-8")
        self.reject("eu")
        pq.write_table(pa.table({"tokens": [[1, 2]]}), self.corpus / "eu.parquet")
        self.reject("columna 'text'")

    def test_jsonl_y_coincidencias(self):
        for lang in DOCS:
            (self.corpus / lang).mkdir()
            doc = json.dumps({"content": self.text if lang == "es" else "otro texto"})
            (self.corpus / lang / "parte.jsonl").write_text(doc, encoding="utf-8")
        result = self.check_corpus()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(self.out.read_text(encoding="utf-8"))["languages"]
        self.assertEqual(report["es"]["n_flagged"], 1)
        self.assertEqual(report["ca"]["n_flagged"], 0)

    def test_bom_sin_texto(self):
        for lang in ("es", "ca", "gl"):
            (self.corpus / f"{lang}.txt").write_text(self.text, encoding="utf-8")
        for ext, opener in (("txt", open), ("txt.gz", gzip.open)):
            with self.subTest(ext=ext):
                path = self.corpus / f"eu.{ext}"
                with opener(path, "wt", encoding="utf-8-sig") as file:
                    file.write("\n")
                self.reject("eu")
                path.unlink()

    def test_bom_con_texto_valido(self):
        for lang, ext in zip(DOCS, ("txt", "txt.gz", "jsonl", "jsonl.gz")):
            opener = gzip.open if ext.endswith(".gz") else open
            doc = json.dumps({"text": self.text}) if ext.startswith("jsonl") else self.text
            with opener(self.corpus / f"{lang}.{ext}", "wt", encoding="utf-8-sig") as file:
                file.write(doc + "\n")
        result = self.check_corpus()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(self.out.read_text(encoding="utf-8"))["languages"]
        for lang in DOCS:
            self.assertEqual(report[lang]["n_flagged"], 1)

    def test_jsonl_incompatible_aunque_haya_texto_valido(self):
        for lang in DOCS:
            (self.corpus / f"{lang}.txt").write_text(self.text, encoding="utf-8")
        for doc in ({"tokens": [1]}, {"text": False}):
            with self.subTest(doc=doc):
                (self.corpus / "ca-parte.jsonl").write_text(json.dumps(doc), encoding="utf-8")
                self.reject("ca-parte.jsonl")

    def test_reserva_parquet(self):
        for lang in DOCS:
            for source in ("wiki", "web"):
                folder = self.corpus / f"{source}-{lang}-train"
                folder.mkdir()
                pq.write_table(pa.table({"text": [self.text]}), folder / "parte-1.parquet")
        result = self.check_corpus("reserva")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(self.out.read_text(encoding="utf-8"))["languages"]
        self.assertEqual(report["gl"]["corpus"]["wiki"]["corpus_docs"], 1)
