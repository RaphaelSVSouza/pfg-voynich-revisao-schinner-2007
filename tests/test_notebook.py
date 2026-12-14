"""Verifica integridade estrutural, sintaxe e chamadas da API no notebook principal."""

from __future__ import annotations

import ast
import json

import pfg
from pfg.corpora import PROJECT_ROOT


def test_schinner_notebook_structure_comments_and_syntax() -> None:
    for rel_path, min_cells in [
        ("notebooks/schinner_2007.ipynb", 8),
        ("notebooks/sensibilidade_grade_lags.ipynb", 10),
        ("notebooks/sensibilidade_intervalo_ajuste.ipynb", 8),
        ("notebooks/ranking_frequencia_tabelas.ipynb", 7),
        ("notebooks/convergencia_ensemble_tabelas.ipynb", 7),
        ("notebooks/controle_comprimento_truncamento.ipynb", 6),
    ]:
        nb_path = PROJECT_ROOT / rel_path
        assert nb_path.exists()
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4

        code_cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
        assert len(code_cells) >= min_cells

        for cell in code_cells:
            source = "".join(cell["source"]).strip()
            assert source.startswith("# ==="), f"Célula {cell['id']} deve iniciar com comentário legível"
            assert cell["outputs"] == [], "Notebook versionado não deve guardar blobs de saída"
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "pfg":
                    assert hasattr(pfg, node.attr), f"Atributo inexistente em pfg: {node.attr}"
                if (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Attribute)
                    and isinstance(node.value.value, ast.Name)
                    and node.value.value.id == "pfg"
                    and node.value.attr == "plots"
                ):
                    assert hasattr(pfg.plots, node.attr), f"Função inexistente em pfg.plots: {node.attr}"
