"""Testes unitários dos leitores de corpora, validação de catálogos e seções EVA."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import pytest
import yaml

from pfg.corpora import (
    TextUnit,
    extract_eva_section,
    load_catalog,
    read_document,
    read_source,
)
from pfg.preprocessing import PreparedCorpus, slice_eva_section


def test_text_preserves_characters_spacing_and_original_line_numbers(tmp_path: Path) -> None:
    source = tmp_path / "plain.txt"
    source.write_bytes("\ufeff  cælum  Straße 漢字\r\n\r\n \t\r\núltima\n".encode())
    assert read_source(source) == [
        TextUnit("  cælum  Straße 漢字", "line:1"),
        TextUnit("última", "line:4"),
    ]


def test_text_rejects_invalid_utf8_and_unknown_format(tmp_path: Path) -> None:
    bad_utf8 = tmp_path / "invalid.txt"
    bad_utf8.write_bytes(b"abc\xff")
    with pytest.raises(UnicodeDecodeError):
        read_source(bad_utf8)

    valid = tmp_path / "plain.txt"
    valid.write_text("abc", encoding="utf-8")
    with pytest.raises(ValueError, match="Formato"):
        read_source(valid, "unknown")
    with pytest.raises(ValueError, match="book"):
        read_source(valid, book="GEN")


def test_gutenberg_removes_pg11_front_matter_toc_headings_and_illustrations(
    tmp_path: Path,
) -> None:
    source = tmp_path / "alice.txt"
    source.write_text(
        "Licence\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK ALICE ***\n"
        "[Illustration]\n"
        "Alice’s Adventures in Wonderland\n"
        "by Lewis Carroll\n"
        "Contents\n"
        " CHAPTER I.     Down the Rabbit-Hole\n"
        " CHAPTER II.    The Pool of Tears\n"
        "\n"
        "CHAPTER I.\n"
        "Down the Rabbit-Hole\n"
        "\n"
        "Alice’s first line.  \n"
        "The second line has a CHAPTER I. reference.\n"
        "[Illustration: Alice]\n"
        "\n"
        "CHAPTER II.\n"
        "The Pool of Tears\n"
        "\n"
        "“Hello,” said Alice.\n"
        "THE END\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK ALICE ***\n"
        "Footer and licence\n",
        encoding="utf-8",
    )
    assert read_source(source, "gutenberg") == [
        TextUnit("Alice’s first line.  ", "line:13"),
        TextUnit("The second line has a CHAPTER I. reference.", "line:14"),
        TextUnit("“Hello,” said Alice.", "line:20"),
    ]


@pytest.mark.parametrize(
    "contents",
    [
        "CHAPTER I.\nText\n",
        "*** START OF THE PROJECT GUTENBERG EBOOK BOOK ***\nCHAPTER I.\nText\n",
        "*** START OF THE PROJECT GUTENBERG EBOOK BOOK ***\n"
        "Contents\nCHAPTER I.  A table entry\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK BOOK ***\n",
    ],
)
def test_gutenberg_rejects_missing_envelope_or_real_chapter(
    tmp_path: Path, contents: str
) -> None:
    source = tmp_path / "bad.txt"
    source.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError):
        read_source(source, "gutenberg")


def test_bible_json_sorts_numerically_and_filters_book(tmp_path: Path) -> None:
    source = tmp_path / "bible.json"
    source.write_text(
        json.dumps(
            {
                "format": "ebible-chapters-v1",
                "chapters": [
                    {"name": "v_020_PSA_100_read.txt", "text": "Psalms.\n100.\nHundred.\n"},
                    {"name": "v_020_PSA_02_read.txt", "text": "Psalms.\n2.\nTwo.\n"},
                    {"name": "v_002_GEN_01_read.txt", "text": "Genesis.\n1.\nFirst book.\n"},
                    {"name": "v_000_000_000_read.txt", "text": "Licence"},
                ],
            }
        ),
        encoding="utf-8",
    )
    assert [u.text for u in read_source(source, "bible_json")] == [
        "First book.",
        "Two.",
        "Hundred.",
    ]
    assert read_source(source, "bible_json", book="GEN") == [
        TextUnit("First book.", "v_002_GEN_01_read.txt:line:3")
    ]
    with pytest.raises(ValueError, match="EXO"):
        read_source(source, "bible_json", book="EXO")


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"format": "other", "chapters": []},
        {"format": "ebible-chapters-v1", "chapters": "bad"},
        {"format": "ebible-chapters-v1", "chapters": [{"name": "v_002_GEN_01_read.txt", "text": "Genesis\n2\nBad"}]},
        {"format": "ebible-chapters-v1", "chapters": [{"name": "v_002_GEN_01_read.txt", "text": "Genesis\n1\nA"}] * 2},
    ],
)
def test_bible_json_rejects_invalid_schema_headers_or_duplicates(
    tmp_path: Path, payload: dict
) -> None:
    source = tmp_path / "bad.json"
    source.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        read_source(source, "bible_json")


def test_transcriptions_preserve_loci_metadata_and_rosettes(tmp_path: Path) -> None:
    eva_file = tmp_path / "eva.evt"
    eva_file.write_text(
        "# header\n"
        "<f1r> {$I=T $Q=A}\n"
        "<f1r.P1.1;A> fachys.shol-\n",
        encoding="utf-8",
    )
    doc = read_document(eva_file, "eva")
    assert doc.units == [TextUnit("fachys.shol-", "<f1r.P1.1;A>")]
    assert doc.metadata["pages"]["f1r"]["attributes"] == {"I": "T", "Q": "A"}

    ros_file = tmp_path / "ros.txt"
    ros_file.write_text("<fRos> <! $Q=N>\n<fRos.2,@Cc> oko.kos\n", encoding="utf-8")
    assert read_source(ros_file, "v101") == [TextUnit("oko.kos", "<fRos.2,@Cc>")]


def test_transcriptions_reject_duplicate_loci_and_duplicate_page_headers(tmp_path: Path) -> None:
    dup_locus = tmp_path / "dup_locus.evt"
    dup_locus.write_text("<f1r.1> chol\n<f1r.1> daiin\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Locus duplicado"):
        read_document(dup_locus, "eva")

    dup_page = tmp_path / "dup_page.evt"
    dup_page.write_text("<f1r> {$I=T}\n<f1r> {$I=H}\n<f1r.1> chol\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Cabeçalho de página duplicado"):
        read_document(dup_page, "eva")


def test_load_catalog_prefers_snapshot_and_slice_eva_section(tmp_path: Path) -> None:
    snap = tmp_path / "snap.json"
    snap.write_text("{}", encoding="utf-8")
    cat_file = tmp_path / "cat.yaml"
    cat_file.write_text(
        yaml.safe_dump(
            {
                "id": "demo",
                "local_path": "orig.zip",
                "sha256": "a" * 64,
                "snapshot": {
                    "local_path": "snap.json",
                    "sha256": sha256(snap.read_bytes()).hexdigest(),
                    "source_format": "bible_json",
                },
            }
        ),
        encoding="utf-8",
    )
    info = load_catalog(cat_file, project_root=tmp_path)
    assert info["local_path"] == snap
    assert info["source_format"] == "bible_json"
    assert info["original_sha256"] == "a" * 64

    eva = PreparedCorpus(
        tokens=["daiin", "qokedy", "chedy"],
        locations=["<f1r.1>", "<f75r.1>", "<f103r.1>"],
        report={"character_count": 16},
    )
    assert extract_eva_section(eva, "herbal") == list("daiin")
    bio = slice_eva_section(eva, "biological")
    assert bio.tokens == ["qokedy"]
    assert bio.walk_length == 5 * 6 + 1

    v101_demo = PreparedCorpus(
        tokens=["89", "RosTok", "o@130;9"],
        locations=["<f1r.1>", "<fRos.2,@Cc>", "<f103r.1>"],
        report={"character_count": 5},
        symbol_tokens=[["8", "9"], ["R", "o"], ["o", "@130;", "9"]],
    )
    rec = slice_eva_section(v101_demo, "recipes")
    assert rec.tokens == ["o@130;9"]
    assert rec.symbol_tokens == [["o", "@130;", "9"]]
    assert rec.walk_length == 5 * 3 + 1
