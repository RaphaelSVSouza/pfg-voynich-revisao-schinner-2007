"""Pula os testes que leem as fontes reais quando elas não estão em data/external/.

O repositório não distribui os textos; veja o README para obtê-los e
``scripts/preparar_fontes.py`` para convertê-los.
"""

from __future__ import annotations

import pytest

from pfg.corpora import PROJECT_ROOT

FONTES = [
    "voynich/only-m.evt",
    "voynich/GC2a-n.txt",
    "voynich/bitrans/STA-v101_def.bit",
    "voynich/bitrans/STA-Eva_Bint.bit",
    "controls/latVUC_readaloud.json",
    "controls/deu1912_readaloud.json",
    "controls/cmn-cu89t_readaloud.json",
    "controls/pg11.txt",
    "controls/idra_rabba.txt",
]


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    faltando = [f for f in FONTES if not (PROJECT_ROOT / "data" / "external" / f).exists()]
    if not faltando:
        return
    pular = pytest.mark.skip(reason=f"fontes ausentes em data/external/: {', '.join(faltando)}")
    for item in items:
        if "dados" in item.keywords:
            item.add_marker(pular)
