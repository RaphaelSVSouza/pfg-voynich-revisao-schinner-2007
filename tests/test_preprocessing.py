"""Testes de normalização, transliteração EVA/v101, segmentação chinesa e receitas."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import pytest

from pfg.corpora import PROJECT_ROOT
from pfg.preprocessing import (
    PinyinSegmenter,
    convert_v101_token,
    load_corpus,
    load_v101_mapping,
    normalize_text,
    preprocess_file,
    romanize_pinyin,
    tokenize_native_v101,
    tokenize_transcription,
)

BITRANS = PROJECT_ROOT / "data/external/voynich/bitrans"


@pytest.fixture(scope="module")
def v101_map() -> dict[str, str]:
    return load_v101_mapping(BITRANS / "STA-v101_def.bit", BITRANS / "STA-Eva_Bint.bit")


def test_normalize_text_profiles_ligatures_accents_and_numbers() -> None:
    tokens, counts = normalize_text("Äpfel Straße cælum cœur É", profile="schinner")
    assert tokens == ["äpfel", "straße", "caelum", "coeur", "e"]
    assert counts["ligatures_expanded"] == 2
    assert counts["accents_folded"] == 1

    tokens_num, c_num = normalize_text("ab12cd 3", numbers="drop")
    assert tokens_num == ["ab", "cd"]
    assert c_num["digits_removed"] == 3

    with pytest.raises(ValueError, match="alfabeto"):
        normalize_text("łódź", profile="schinner")
    with pytest.raises(ValueError, match="controle"):
        normalize_text("ab\x00cd")


def test_pinyin_and_word_segmentation_preserve_character_stream(tmp_path: Path) -> None:
    raw_han = "起初，上帝創造天地。"
    assert romanize_pinyin("女") == "nü"
    dictionary = tmp_path / "words.txt"
    dictionary.write_text("上帝 100 n\n天地 100 n\n起初 100 n\n創造 100 v\n", encoding="utf-8")

    segmenter = PinyinSegmenter(
        method="maximum",
        dictionary=dictionary,
        expected_sha256=sha256(dictionary.read_bytes()).hexdigest(),
    )
    seg_tokens, _ = normalize_text(
        segmenter.romanize(raw_han), profile="schinner", punctuation="delete"
    )
    syl_tokens, _ = normalize_text(
        romanize_pinyin(raw_han), profile="schinner", punctuation="delete"
    )
    assert seg_tokens == ["qichu", "shangdi", "chuangzao", "tiandi"]
    assert "".join(seg_tokens) == "".join(syl_tokens)

    with pytest.raises(ValueError, match="SHA-256"):
        PinyinSegmenter(method="maximum", dictionary=dictionary, expected_sha256="0" * 64)


@pytest.mark.dados
def test_v101_mapping_and_eva_transcription_policies(v101_map: dict[str, str]) -> None:
    assert convert_v101_token("489", v101_map) == "qdy"
    assert convert_v101_token("@185;", v101_map) == "qo"

    dropped, c_drop = tokenize_transcription(
        "chol.ch**ol.daiin.&252;ol.q?o!", "eva", uncertainty="drop_token"
    )
    assert dropped == ["chol", "daiin"]
    assert c_drop["tokens_dropped"] == 3

    stripped, c_strip = tokenize_transcription(
        "ch*ol.&252;ol.o'oiin.?q%o.&*.!!!", "eva", uncertainty="strip_characters"
    )
    assert stripped == ["chol", "ol", "ooiin", "qo"]
    assert c_strip["incomplete_tokens_preserved"] == 4
    assert c_strip["tokens_dropped"] == 1

    v101_tokens, _ = tokenize_transcription(
        "4.9.4@202;9", "v101", uncertainty="drop_token", mapping=v101_map
    )
    assert v101_tokens == ["q", "y"]


def test_native_v101_preserves_atomic_glyphs_without_collapsing_sequences() -> None:
    words, counts = tokenize_native_v101(
        "<%>A.a.9.@193;.4?9.cc.@170;o<$>",
        ["A", "a", "9", "4", "@193;", "cc", "@170;o"],
    )
    assert words == [["A"], ["a"], ["9"], ["@193;"], ["c", "c"], ["@170;", "o"]]
    assert counts["tokens_dropped"] == 1


def test_preprocess_file_validations_and_strip_characters_restriction(tmp_path: Path) -> None:
    natural = tmp_path / "text.txt"
    natural.write_text("one two", encoding="utf-8")

    # Regressão: strip_characters deve ser rejeitado em textos naturais.
    with pytest.raises(ValueError, match="strip_characters"):
        preprocess_file(natural, source_format="text", uncertainty="strip_characters")

    with pytest.raises(ValueError, match="SHA-256"):
        preprocess_file(natural, expected_sha256="0" * 64)

    eva_sample = tmp_path / "sample.evt"
    eva_sample.write_text("<f1r.1> daiin.ch*l.shol-\n", encoding="utf-8")
    res = preprocess_file(
        eva_sample,
        source_format="eva",
        profile="schinner",
        uncertainty="strip_characters",
    )
    assert res.tokens == ["daiin", "chl", "shol"]
    assert res.report["complete_token_statistics"] == {
        "token_count": 2,
        "unique_token_count": 2,
        "character_count": 9,
    }


@pytest.mark.dados
def test_load_corpus_supports_both_v101_modes_and_verifies_counts() -> None:
    eva_lit = load_corpus("eva", recipe="literal")
    eva_cal = load_corpus("eva", recipe="calibrated")
    assert (eva_lit.token_count, eva_lit.type_count, eva_lit.symbol_count) == (36215, 6979, 180437)
    assert (eva_cal.token_count, eva_cal.type_count, eva_cal.symbol_count) == (38533, 7766, 190886)

    v_eva = load_corpus("v101_eva", recipe="calibrated")
    v_nat = load_corpus("v101_native", recipe="calibrated")
    assert v_eva.symbol_tokens is None
    assert (v_eva.token_count, v_eva.symbol_count) == (40587, 193968)
    assert v_nat.symbol_tokens is not None
    assert (v_nat.token_count, v_nat.symbol_count) == (40621, 158632)


@pytest.mark.dados
def test_load_idra_rabba_aramaic_parser_and_27_symbol_alphabet() -> None:
    from pfg.encoding import ARAMAIC_ALPHABET

    assert len(ARAMAIC_ALPHABET) == 27
    idra = load_corpus("idra_rabba", recipe="calibrated")
    assert idra.metadata["paragraph_count"] == 378
    assert idra.token_count == 15660
    assert idra.type_count == 4031
    assert idra.symbol_count == 68433
    assert idra.walk_length == 342166
    assert set(idra.symbols) == set(ARAMAIC_ALPHABET)

    with pytest.raises(ValueError, match="aramaico"):
        normalize_text("אבא abc", profile="aramaic", punctuation="delete")
