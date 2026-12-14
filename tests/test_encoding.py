"""Testes da codificação de 5 bits, extensão de espaços e sorteio de tabelas."""

from __future__ import annotations

import numpy as np
import pytest

from pfg.encoding import (
    FIVE_BIT_CODES,
    SCHINNER_ALPHABET,
    encode_corpus,
    encode_five_bits,
    encode_symbols,
    encode_with_map,
    index_symbols,
    mapping_to_step_table,
    sample_code_table,
)
from pfg.preprocessing import PreparedCorpus
from pfg.random_walk import random_walk


def test_fixed_five_bits_and_optional_space_diagnostics() -> None:
    assert encode_five_bits(["ab", "zäöüß"]) == "00000000011100111010110111110011101"
    with pytest.raises(ValueError, match="5 bits"):
        encode_five_bits(["olá"])

    # Regressão: distinct_symbols só soma espaço quando space_count > 0.
    single = PreparedCorpus(["ab"], ["line:1"], {})
    enc_single = encode_corpus(single, include_spaces=True)["encoding"]
    assert enc_single["space_count"] == 0
    assert enc_single["distinct_symbols"] == 2

    two = PreparedCorpus(["a", "b"], ["line:1", "line:1"], {})
    res_two = encode_corpus(two, include_spaces=True)
    assert res_two["bits"] == "000001111000001"
    assert res_two["encoding"]["space_count"] == 1
    assert res_two["encoding"]["distinct_symbols"] == 3


def test_external_table_injectivity_and_shared_tail_support() -> None:
    with pytest.raises(ValueError):
        encode_symbols(["a", "b"], strategy="fixed", mapping={"a": "00000", "b": "00001"})

    # Por padrão, colisão de códigos deve falhar.
    with pytest.raises(ValueError, match="distintos"):
        encode_symbols(["a", "b"], strategy="table", mapping={"a": "00000", "b": "00000"})

    # Com allow_shared_tail=True, registra a cauda compartilhada.
    bits, meta = encode_symbols(
        ["a", "b", "c"],
        strategy="table",
        mapping={"a": "00000", "b": "11111", "c": "11111"},
        allow_shared_tail=True,
    )
    assert bits == "000001111111111"
    assert meta["tail_distinct_symbols"] == 2
    assert meta["tail_occurrences"] == 2


def test_sample_code_table_modes_and_vectorized_step_equivalence() -> None:
    pool30 = list(FIVE_BIT_CODES.values())
    t1 = sample_code_table(
        list("abcde"),
        mode="uniform",
        seed=2007,
        shared_alphabet=list(SCHINNER_ALPHABET),
        code_pool=pool30,
    )
    t2 = sample_code_table(
        list("xyzäöüß"),
        mode="uniform",
        seed=2007,
        shared_alphabet=list(SCHINNER_ALPHABET),
        code_pool=pool30,
    )
    assert t1["mapping"] == t2["mapping"]
    assert len(set(t1["mapping"].values())) == 30

    # Verifica que o mapeamento vetorizado de passos produz a mesma caminhada de random_walk(bits).
    symbols = list("abacdaefzäöüß")
    alphabet, ids = index_symbols(symbols)
    step_table = mapping_to_step_table(alphabet, t1["mapping"])
    steps = step_table[ids].reshape(-1)
    walk_vec = np.concatenate(([0], np.cumsum(steps, dtype=np.int64)))
    walk_str = random_walk(encode_with_map(symbols, t1["mapping"]))
    np.testing.assert_array_equal(walk_vec, walk_str)

    # Modo stratified_hamming com 35 símbolos mantém s00 no estrato 2/3 uns e fixa a cauda na 32ª posição (estrato 0/5).
    many_symbols: list[str] = []
    for idx in range(35):
        many_symbols.extend([f"s{idx:02d}"] * (100 - idx * 2))
    strat = sample_code_table(many_symbols, mode="stratified_hamming", seed=2007)
    assert strat["tail_distinct_symbols"] == 4
    assert strat["mapping"]["s00"].count("1") in (2, 3)
    assert strat["mapping"]["s34"].count("1") in (0, 5)
    assert {strat["mapping"][f"s{idx:02d}"] for idx in range(31, 35)} == {strat["mapping"]["s34"]}

    # Em corpus sem alfabeto compartilhado (>31 símbolos), uniform e frequency_rank coincidem com a cauda na 32ª posição.
    unif_tail = sample_code_table(many_symbols, mode="uniform", seed=2007)
    freq_tail = sample_code_table(many_symbols, mode="frequency_rank", seed=2007)
    assert unif_tail["mapping"] == freq_tail["mapping"]


def test_frequency_rank_shared_codes_and_tail_uses_last_code() -> None:
    from random import Random

    first = list('aaabbc')
    second = list('xxxyyz')
    first_map = sample_code_table(first, mode='frequency_rank', seed=73)['mapping']
    second_map = sample_code_table(second, mode='frequency_rank', seed=73)['mapping']
    assert [first_map[c] for c in 'abc'] == [second_map[c] for c in 'xyz']
    many = []
    for i in range(35):
        many.extend([f's{i:02d}'] * (100 - i))
    result = sample_code_table(many, mode='frequency_rank', seed=73)
    shuffled = [format(i, '05b') for i in range(32)]
    Random(73).shuffle(shuffled)
    assert [result['mapping'][f's{i:02d}'] for i in range(31)] == shuffled[:31]
    assert {result['mapping'][f's{i:02d}'] for i in range(31, 35)} == {shuffled[31]}
    assert result['tail_distinct_symbols'] == 4
    assert sample_code_table(list('bbaa'), mode='frequency_rank', seed=73)['mapping']['a'] == shuffled[0]


def test_aramaic_27_symbol_fixed_and_uniform_encoding() -> None:
    from pfg.encoding import ARAMAIC_ALPHABET, ARAMAIC_FIVE_BIT_CODES, uniform_alphabet_and_pool

    assert len(ARAMAIC_ALPHABET) == 27
    assert len(ARAMAIC_FIVE_BIT_CODES) == 27
    corpus = PreparedCorpus(["אדרא", "רבא", "ךםןףץ"], ["para:1"] * 3, {})
    enc = encode_corpus(corpus, strategy="fixed")
    assert enc["encoding"]["bit_count"] == 5 * len(corpus.symbols)
    assert enc["encoding"]["alphabet"] == ARAMAIC_ALPHABET
    assert enc["encoding"]["tail_distinct_symbols"] == 0

    shared, pool = uniform_alphabet_and_pool(corpus.symbols)
    assert shared == list(ARAMAIC_ALPHABET)
    assert pool is not None and len(pool) == 32
    tbl = sample_code_table(corpus.symbols, mode="uniform", seed=2007, shared_alphabet=shared, code_pool=pool)
    assert len(set(tbl["mapping"].values())) == 27
    assert tbl["tail_distinct_symbols"] == 0
