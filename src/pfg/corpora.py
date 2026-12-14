"""Leitura das fontes locais (obtidas pelo usuário) e recorte das seções EVA."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import yaml

from pfg.references import TABLE2_SECTIONS

PROJECT_ROOT = Path(__file__).resolve().parents[2]

_CHAPTER = re.compile(r"CHAPTER ([IVXLCDM]+|[0-9]+)\.?", re.IGNORECASE)
_BIBLE_MEMBER = re.compile(r".+_([0-9]{3})_([A-Z0-9]{3})_([0-9]+)_read\.txt")
_LOCUS_LINE = re.compile(r"<([^<>\s]+)>[ \t]*(.*)")
_PAGE = re.compile(r"f(?:[0-9]+[rv][0-9]*|Ros)")
_TEXT_LOCUS = re.compile(r"f(?:[0-9]+[rv][0-9]*|Ros)\.[^<>\s]+")
_FOLIO_NUMBER = re.compile(r"<f(\d+)")

# pg11 coloca o subtítulo na linha seguinte ao cabeçalho de cada capítulo.
_ALICE_CHAPTER_TITLES: dict[str, str] = {
    "I": "Down the Rabbit-Hole",
    "II": "The Pool of Tears",
    "III": "A Caucus-Race and a Long Tale",
    "IV": "The Rabbit Sends in a Little Bill",
    "V": "Advice from a Caterpillar",
    "VI": "Pig and Pepper",
    "VII": "A Mad Tea-Party",
    "VIII": "The Queen’s Croquet-Ground",
    "IX": "The Mock Turtle’s Story",
    "X": "The Lobster Quadrille",
    "XI": "Who Stole the Tarts?",
    "XII": "Alice’s Evidence",
}

SUPPORTED_FORMATS = {"text", "gutenberg", "bible_json", "eva", "v101", "aramaic_zohar"}
_ZOHAR_EDITORIAL_BRACKET = re.compile(r"\[[^\]]*\]")
_ZOHAR_BIBLICAL_CITATION = re.compile(r"\([^)]*\)")


@dataclass(frozen=True)
class TextUnit:
    """Texto de uma linha/unidade e sua localização rastreável na fonte."""

    text: str
    location: str


@dataclass
class SourceDocument:
    """Trechos textuais extraídos e metadados preservados fora do fluxo de análise."""

    units: list[TextUnit]
    metadata: dict = field(default_factory=dict)


def load_catalog(catalog_path: str | Path, *, project_root: Path = PROJECT_ROOT) -> dict:
    """Lê um catálogo YAML em configs/corpora/ e resolve o arquivo local esperado."""
    full_path = Path(catalog_path)
    if not full_path.is_absolute():
        full_path = project_root / full_path
    raw = yaml.safe_load(full_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "id" not in raw:
        raise ValueError(f"Catálogo de corpus inválido: {full_path}")
    selected = raw.get("snapshot", raw)
    return {
        "id": raw["id"],
        "title": raw.get("title"),
        "version": raw.get("version"),
        "local_path": project_root / selected["local_path"],
        # Opcional: quando presente, a leitura confere o SHA-256 do arquivo.
        "sha256": selected.get("sha256"),
        "source_format": selected.get("source_format"),
        "original_path": raw.get("local_path") if "snapshot" in raw else None,
        "original_sha256": raw.get("sha256") if "snapshot" in raw else None,
    }


def read_source(
    path: str | Path,
    source_format: str = "text",
    *,
    book: str | None = None,
) -> list[TextUnit]:
    """Retorna apenas os trechos textuais; use read_document para metadados."""
    return read_document(path, source_format, book=book).units


def read_document(
    path: str | Path,
    source_format: str = "text",
    *,
    book: str | None = None,
) -> SourceDocument:
    """Lê text, gutenberg, bible_json, eva ou v101 sem normalizar caracteres."""
    if source_format not in SUPPORTED_FORMATS:
        raise ValueError(f"Formato de fonte desconhecido: {source_format!r}")
    if book is not None and source_format != "bible_json":
        raise ValueError("O filtro 'book' é aceito apenas para source_format='bible_json'")
    source_path = Path(path)
    if source_format == "bible_json":
        return SourceDocument(_read_bible_json(source_path, book))
    contents = source_path.read_text(encoding="utf-8-sig")
    units = _text_units(contents)
    if source_format == "gutenberg":
        return SourceDocument(_read_gutenberg(units))
    if source_format == "aramaic_zohar":
        return _read_aramaic_zohar(units)
    if source_format in {"eva", "v101"}:
        return _read_transcription(units)
    return SourceDocument(units)


def _text_units(contents: str, prefix: str = "") -> list[TextUnit]:
    return [
        TextUnit(line, f"{prefix}line:{number}")
        for number, line in enumerate(contents.splitlines(), 1)
        if line.strip()
    ]


def _read_gutenberg(units: list[TextUnit]) -> list[TextUnit]:
    """Extrai o corpo literário entre os marcadores Gutenberg da edição pg11."""
    start = next(
        (
            i
            for i, unit in enumerate(units)
            if unit.text.startswith("*** START OF THE PROJECT GUTENBERG")
        ),
        -1,
    )
    end = next(
        (
            i
            for i, unit in enumerate(units)
            if unit.text.startswith("*** END OF THE PROJECT GUTENBERG")
        ),
        -1,
    )
    if start < 0 or end <= start:
        raise ValueError("Marcadores de início/fim do Project Gutenberg ausentes ou invertidos")
    body = units[start + 1 : end]
    first_chapter = next(
        (i for i, unit in enumerate(body) if _CHAPTER.fullmatch(unit.text.strip())),
        None,
    )
    if first_chapter is None:
        raise ValueError("Capítulo Gutenberg isolado não encontrado")

    result: list[TextUnit] = []
    expected_title: str | None = None
    for unit in body[first_chapter:]:
        text = unit.text.strip()
        chapter = _CHAPTER.fullmatch(text)
        if chapter:
            expected_title = _ALICE_CHAPTER_TITLES.get(chapter.group(1).upper())
            continue
        if re.fullmatch(r"\[Illustration(?::[^\]]*)?\]", text, re.IGNORECASE):
            continue
        if text != expected_title:
            result.append(unit)
        expected_title = None
    if result and result[-1].text.strip() == "THE END":
        result.pop()
    return result


def _read_aramaic_zohar(units: list[TextUnit]) -> SourceDocument:
    """Extrai os parágrafos aramaicos do Zohar (Pritzker) removendo metadados e marcações editoriais.

    - Recorta o corpo entre o cabeçalho ``אדרא רבא`` e o aviso de direitos autorais ``©...``;
    - Remove colchetes de paginação/fólio (``[p. 318]``, ``[קכח ע"א]``) e citações bíblicas
      entre parênteses (``(תהלים קיט:126)``, ``(שם)``);
    - Preserva a localização por parágrafo (``para:1`` .. ``para:N``).
    """
    start = next((i + 1 for i, unit in enumerate(units) if unit.text.strip() == "אדרא רבא"), 0)
    end = next(
        (i for i, unit in enumerate(units) if i >= start and unit.text.strip().startswith("©")),
        len(units),
    )
    body = units[start:end]
    result: list[TextUnit] = []
    brackets_removed = 0
    citations_removed = 0
    for para_idx, unit in enumerate(body, 1):
        cleaned, n_br = _ZOHAR_EDITORIAL_BRACKET.subn(" ", unit.text)
        cleaned, n_cit = _ZOHAR_BIBLICAL_CITATION.subn(" ", cleaned)
        brackets_removed += n_br
        citations_removed += n_cit
        cleaned = " ".join(cleaned.split())
        if cleaned:
            result.append(TextUnit(cleaned, f"para:{para_idx}"))
    if not result:
        raise ValueError("Nenhum parágrafo aramaico encontrado no documento Zohar")
    return SourceDocument(
        result,
        {
            "paragraph_count": len(result),
            "editorial_brackets_removed": brackets_removed,
            "biblical_citations_removed": citations_removed,
        },
    )


def _read_bible_json(path: Path, book: str | None) -> list[TextUnit]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("format") != "ebible-chapters-v1":
        raise ValueError("Formato da cópia de capítulos eBible inválido")
    chapters_raw = document.get("chapters")
    if not isinstance(chapters_raw, list):
        raise ValueError("Lista de capítulos eBible inválida")
    members: dict[str, str] = {}
    for chapter in chapters_raw:
        if (
            not isinstance(chapter, dict)
            or not isinstance(chapter.get("name"), str)
            or not isinstance(chapter.get("text"), str)
        ):
            raise ValueError("Capítulo inválido na cópia eBible")
        name = chapter["name"]
        if name in members:
            raise ValueError(f"Capítulo duplicado na cópia eBible: {name}")
        members[name] = chapter["text"]

    selected_book = book.upper() if book is not None else None
    ordered: list[tuple[int, int, str]] = []
    for name in members:
        match = _BIBLE_MEMBER.fullmatch(Path(name).name)
        if not match or name.endswith("/"):
            continue
        order_str, code, chapter_str = match.groups()
        chapter_num = int(chapter_str)
        if int(order_str) == 0 or code == "000" or chapter_num == 0:
            continue
        if selected_book is None or code == selected_book:
            ordered.append((int(order_str), chapter_num, name))
    if not ordered:
        raise ValueError(f"Nenhum capítulo eBible encontrado para {selected_book or 'todos'}")

    result: list[TextUnit] = []
    for _, chapter_num, name in sorted(ordered):
        units = _text_units(members[name], prefix=f"{name}:")
        if len(units) < 3 or units[1].text.strip() not in {str(chapter_num), f"{chapter_num}."}:
            raise ValueError(f"Cabeçalho do capítulo {chapter_num} inválido em {name}")
        result.extend(units[2:])
    return result


def _read_transcription(units: list[TextUnit]) -> SourceDocument:
    """Lê transcrições IVTFF/EVMT rejeitando cabeçalhos de página ou loci duplicados."""
    result: list[TextUnit] = []
    metadata: dict = {"pages": {}, "loci": {}, "headers": []}
    for unit in units:
        line = unit.text.lstrip()
        if line.startswith("#"):
            metadata["headers"].append({"location": unit.location, "text": unit.text})
            continue
        match = _LOCUS_LINE.fullmatch(line)
        if match:
            locus, text = match.groups()
            if _PAGE.fullmatch(locus) and (
                (text.startswith("{$") and text.rstrip().endswith("}"))
                or (text.startswith("<!") and text.rstrip().endswith(">"))
            ):
                if locus in metadata["pages"]:
                    raise ValueError(f"Cabeçalho de página duplicado na transcrição: <{locus}>")
                metadata["pages"][locus] = {
                    "attributes": dict(re.findall(r"\$([A-Za-z])=([^\s{}<>]+)", text)),
                    "raw": unit.text,
                    "location": unit.location,
                }
                continue
            if _TEXT_LOCUS.fullmatch(locus) and text.strip():
                location = f"<{locus}>"
                if location in metadata["loci"]:
                    raise ValueError(f"Locus duplicado na transcrição: {location}")
                result.append(TextUnit(text, location))
                metadata["loci"][location] = {
                    "page": locus.split(".", 1)[0],
                    "raw_text": text,
                    "inline_tags": re.findall(r"<[^<>]*>", text),
                }
                continue
        raise ValueError(f"Registro de transcrição inválido em {unit.location}")
    return SourceDocument(result, metadata)


def extract_eva_section_tokens(eva_corpus, section_name: str) -> tuple[list[str], list[str]]:
    """Extrai os tokens e localizações pertencentes ao intervalo de fólios da seção."""
    if section_name not in TABLE2_SECTIONS:
        raise ValueError(f"Seção desconhecida da Tabela 2: {section_name!r}")
    low, high = TABLE2_SECTIONS[section_name]["folios"]
    tokens: list[str] = []
    locations: list[str] = []
    for token, location in zip(eva_corpus.tokens, eva_corpus.locations, strict=True):
        if location.startswith("<fRos."):
            continue
        match = _FOLIO_NUMBER.match(location)
        if match is None:
            raise ValueError(f"Locus sem fólio numérico: {location!r}")
        if low <= int(match.group(1)) <= high:
            tokens.append(token)
            locations.append(location)
    if not tokens:
        raise ValueError(f"Seção {section_name!r} não contém tokens")
    return tokens, locations


def extract_eva_section(eva_corpus, section_name: str) -> list[str]:
    """Extrai a sequência linear de caracteres pertencentes a uma seção da Tabela 2."""
    tokens, _ = extract_eva_section_tokens(eva_corpus, section_name)
    return list("".join(tokens))
