"""Converte as fontes baixadas manualmente para os formatos lidos pelo pipeline.

O repositório não distribui nenhum texto. Quem for reproduzir os experimentos
baixa cada fonte pelos links do README e a coloca em ``data/external/``; este
script faz as duas conversões necessárias antes da leitura:

* pacotes ``*_readaloud.zip`` do eBible -> ``*_readaloud.json`` (um registro
  por capítulo, com nome e texto do membro preservados byte a byte);
* transcrição EVA ``only-m.evt.gz`` -> ``only-m.evt`` (descompactação simples).

As demais fontes (Alice, v101, tabelas Bitrans e *Idra Rabba*) são lidas como
foram baixadas. Uso::

    uv run python scripts/preparar_fontes.py            # converte o que encontrar
    uv run python scripts/preparar_fontes.py --verificar # só lista o que falta
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import zipfile

RAIZ = Path(__file__).resolve().parents[1]
CONTROLES = RAIZ / "data" / "external" / "controls"
VOYNICH = RAIZ / "data" / "external" / "voynich"

PACOTES_EBIBLE = ("latVUC", "deu1912", "cmn-cu89t")

# Arquivos que o pipeline lê diretamente (caminho relativo a data/external/).
ESPERADOS = {
    "voynich/only-m.evt": "EVA 1.6e6, voto majoritário (gerado a partir de only-m.evt.gz)",
    "voynich/GC2a-n.txt": "transliteração v101",
    "voynich/bitrans/STA-v101_def.bit": "tabela Bitrans v101 -> STA",
    "voynich/bitrans/STA-Eva_Bint.bit": "tabela Bitrans STA -> EVA",
    "controls/latVUC_readaloud.json": "Vulgata (gerado a partir do ZIP do eBible)",
    "controls/deu1912_readaloud.json": "Lutero 1912 (gerado a partir do ZIP do eBible)",
    "controls/cmn-cu89t_readaloud.json": "Bíblia chinesa (gerado a partir do ZIP do eBible)",
    "controls/pg11.txt": "Alice no País das Maravilhas",
    "controls/idra_rabba.txt": "Idra Rabba (texto aramaico)",
}


def ebible_zip_para_json(origem: Path, destino: Path) -> int:
    """Grava os membros ``.txt`` do ZIP no formato ``ebible-chapters-v1``.

    Os membros são ordenados pelo nome (sem diretórios) e decodificados como
    UTF-8 sem conversão de fim de linha, como na cópia usada nos experimentos.
    """
    capitulos = []
    with zipfile.ZipFile(origem) as pacote:
        for info in pacote.infolist():
            nome = Path(info.filename).name
            if info.is_dir() or not nome.endswith(".txt"):
                continue
            texto = pacote.read(info).decode("utf-8-sig")
            capitulos.append({"name": nome, "text": texto})
    nomes = [c["name"] for c in capitulos]
    if len(nomes) != len(set(nomes)):
        raise ValueError(f"Nomes de capítulo repetidos em {origem}")
    capitulos.sort(key=lambda c: c["name"])
    documento = {"format": "ebible-chapters-v1", "chapters": capitulos}
    destino.write_text(json.dumps(documento, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return len(capitulos)


def descompactar_gzip(origem: Path, destino: Path) -> int:
    dados = gzip.decompress(origem.read_bytes())
    destino.write_bytes(dados)
    return len(dados)


def preparar() -> None:
    for codigo in PACOTES_EBIBLE:
        origem = CONTROLES / f"{codigo}_readaloud.zip"
        if origem.exists():
            n = ebible_zip_para_json(origem, origem.with_suffix(".json"))
            print(f"[ok] {origem.name} -> {origem.with_suffix('.json').name} ({n} capítulos)")
    origem = VOYNICH / "only-m.evt.gz"
    if origem.exists():
        n = descompactar_gzip(origem, VOYNICH / "only-m.evt")
        print(f"[ok] {origem.name} -> only-m.evt ({n} bytes)")


def verificar() -> bool:
    faltando = [(rel, desc) for rel, desc in ESPERADOS.items()
                if not (RAIZ / "data" / "external" / rel).exists()]
    for rel, desc in faltando:
        print(f"[falta] data/external/{rel} — {desc}")
    if not faltando:
        print("Todas as fontes esperadas estão em data/external/.")
    return not faltando


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verificar", action="store_true", help="apenas lista as fontes ausentes")
    args = parser.parse_args()
    if not args.verificar:
        preparar()
    verificar()


if __name__ == "__main__":
    main()
