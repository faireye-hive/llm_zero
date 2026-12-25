"""Executa as células versionadas em CPU sem rede ou credenciais de nuvem."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile
import sys

ROOT = Path(__file__).resolve().parents[1]


def run_notebook(platform, folder, **options):
    path = ROOT/"notebook"/f"v5_{platform}.ipynb"
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    cells = nb["cells"]
    assert len({cell["id"] for cell in cells}) == len(cells)
    ns = {"__name__": "__main__"}
    with patch.object(sys, "path", sys.path.copy()), redirect_stdout(io.StringIO()):
        for cell in cells:
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            # Somente armazenamento, checkout e download dependem da plataforma.
            source = source.replace('REPO_LOCAL = ""', f"REPO_LOCAL = {str(ROOT)!r}")
            source = source.replace('GERAR_ZIP = False', 'GERAR_ZIP = True')
            if "from google.colab import files" in source:
                continue
            exec(compile(source, str(path)+cell["id"], "exec"), ns)
            if "Pasta das experiências" in source:
                ns.update(DESTINO=folder/"exp", TEMPORARIO=folder)
            if 'MODO = "demo"' in source:
                ns.update(options)
    return ns


class NotebookTests(unittest.TestCase):
    def test_both_platforms_and_restored_run(self):
        for platform in ("colab", "kaggle"):
            with self.subTest(platform=platform), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                demo = run_notebook(platform, folder)
                self.assertEqual(demo["meta"]["step"], 8)
                self.assertEqual(len(demo["arquivos"]), 2)
                before, after = demo["relatorio"]["models"]
                self.assertEqual(before["text"]["delta_val_loss"], 0)
                self.assertEqual(before["chat"]["val"]["tokens"], after["chat"]["val"]["tokens"])
                self.assertEqual(demo["relatorio"]["datasets"]["chat"]["turn_end"], "each")
                with ZipFile(demo["arquivos"][1]) as z:
                    self.assertIn("ajuste/model/last.npz", z.namelist())
                    self.assertIn("ajuste/tokens/val.bin", z.namelist())
                    z.extractall(folder/"importado")
                resumed = run_notebook(platform, folder, MODO="retomar", NOME="nova",
                                       ETAPA_ANTERIOR=folder/"importado"/"ajuste", COPIAR_ANTES=True,
                                       TOTAL_RETOMADA=9)
                self.assertEqual(resumed["meta"]["step"], 9)
                self.assertEqual(resumed["meta"]["settings"]["loss_mode"], "assistant")

    def test_custom_jsonl_and_question_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source, pairs = folder/"codigo.jsonl", folder/"faq.jsonl"
            source.write_text("".join(json.dumps(dict(text=f"def f{i}(x):\n    return x + {i}\n",
                                                       source_id=f"arquivo-{i}"))+"\n"
                                      for i in range(80)), encoding="utf-8")
            pairs.write_text("".join(json.dumps(dict(pergunta=f"Qual número vem após {i}?",
                                                     resposta=str(i+1)))+"\n"
                                     for i in range(80)), encoding="utf-8")
            base = run_notebook("kaggle", folder, MODO="base", NOME="original", CORPUS=source,
                                PASSOS_BASE=2)
            self.assertEqual(base["TIPO"], "base")
            adjusted = run_notebook("colab", folder, MODO="ajuste", PERFIL="perguntas", NOME="faq",
                                    INSTRUCOES=pairs, BASE_EXISTENTE=base["arquivo"], PASSOS_AJUSTE=2)
            self.assertEqual(adjusted["meta"]["step"], 2)
            read = run_notebook("kaggle", folder, MODO="avaliar", ETAPA_ANTERIOR=adjusted["ETAPA"])
            self.assertEqual(read["arquivo"], adjusted["arquivo"])
            both = run_notebook("colab", folder, MODO="completo", CORPUS=source, INSTRUCOES=pairs,
                                PASSOS_BASE=2, PASSOS_AJUSTE=2, NOME="duas-fases")
            self.assertEqual(both["TIPO"], "sft")
