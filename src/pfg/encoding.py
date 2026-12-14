"""Codificação em cinco bits: tabela fixa, tabela explícita e sorteio por semente."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from numbers import Integral
import random
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pfg.preprocessing import PreparedCorpus

# Ordem alfabética fixa do projeto (30 caracteres descritos por Schinner, p. 97).
SCHINNER_ALPHABET: str = "abcdefghijklmnopqrstuvwxyzäöüß"
FIVE_BIT_CODES: dict[str, str] = {
    char: format(index, "05b") for index, char in enumerate(SCHINNER_ALPHABET)
}
# Alfabeto aramaico/hebraico de 27 símbolos (22 letras + 5 formas finais sofit: ך ם ן ף ץ).
ARAMAIC_ALPHABET: str = "".join(chr(cp) for cp in range(0x05D0, 0x05EB))
ARAMAIC_FIVE_BIT_CODES: dict[str, str] = {
    char: format(index, "05b") for index, char in enumerate(ARAMAIC_ALPHABET)
}
SPACE_FIVE_BIT_CODE: str = "11110"

HAMMING_TIERS: tuple[int, ...] = tuple(abs(2 * code.bit_count() - 5) for code in range(32))
VALID_SAMPLE_MODES: tuple[str, ...] = ("uniform", "stratified_hamming", "frequency_rank")


def _validate_five_bit_code(code: object) -> bool:
    return isinstance(code, str) and len(code) == 5 and not (set(code) - {"0", "1"})


def _fixed_code_table_for_symbols(symbols: Sequence[str]) -> tuple[dict[str, str], str]:
    """Seleciona a tabela alfabética fixa de 5 bits compatível (Schinner 30 ou Aramaico 27)."""
    sym_set = set(symbols)
    if sym_set <= FIVE_BIT_CODES.keys():
        return FIVE_BIT_CODES, SCHINNER_ALPHABET
    if sym_set <= ARAMAIC_FIVE_BIT_CODES.keys():
        return ARAMAIC_FIVE_BIT_CODES, ARAMAIC_ALPHABET
    return FIVE_BIT_CODES, SCHINNER_ALPHABET


def encode_five_bits(tokens: Iterable[str], *, include_spaces: bool = False) -> str:
    """Codifica tokens na tabela alfabética fixa (Schinner 30 ou Aramaico 27); espaço = 11110."""
    token_list = list(tokens)
    all_chars = "".join(token_list)
    table, _ = _fixed_code_table_for_symbols(all_chars)
    encoded_tokens: list[str] = []
    for token in token_list:
        codes: list[str] = []
        for char in token:
            if char not in table:
                raise ValueError(f"Caractere sem código na tabela fixa de 5 bits: {char!r}")
            codes.append(table[char])
        encoded_tokens.append("".join(codes))
    separator = SPACE_FIVE_BIT_CODE if include_spaces else ""
    return separator.join(encoded_tokens)


def encode_with_map(symbols: Iterable[str], mapping: Mapping[str, str]) -> str:
    """Concatena os códigos de 5 bits para uma sequência de símbolos."""
    return "".join(mapping[symbol] for symbol in symbols)


def encode_symbols(
    symbols: Sequence[str],
    *,
    strategy: str = "fixed",
    mapping: Mapping[str, str] | None = None,
    allow_shared_tail: bool = False,
) -> tuple[str, dict]:
    """Codifica uma sequência de símbolos em 5 bits e retorna metadados do codebook.

    Por padrão, tabelas externas devem ser injetivas. Defina ``allow_shared_tail=True``
    quando codificar vocabulários maiores que 32 símbolos (ex.: ``v101_native`` com
    cauda compartilhada no 32º código).
    """
    symbol_list = list(symbols)
    if not symbol_list or any(not isinstance(s, str) or not s for s in symbol_list):
        raise ValueError("Use uma sequência não vazia de símbolos textuais não vazios")
    if strategy not in {"fixed", "table"}:
        raise ValueError(f"Estratégia inválida: {strategy!r}. Use 'fixed' ou 'table'")
    if strategy == "fixed":
        if mapping is not None:
            raise ValueError("Use strategy='table' ao fornecer um dicionário de códigos externo")
        fixed_table, _ = _fixed_code_table_for_symbols(symbol_list)
        active_map: dict[str, str] = dict(fixed_table)
    else:
        if not isinstance(mapping, Mapping) or not mapping:
            raise ValueError("strategy='table' exige um dicionário de códigos não vazio")
        active_map = dict(mapping)

    if any(
        not isinstance(sym, str) or not sym or not _validate_five_bit_code(code)
        for sym, code in active_map.items()
    ):
        raise ValueError("A tabela deve mapear símbolos não vazios para strings binárias de 5 bits")
    if not allow_shared_tail and len(set(active_map.values())) != len(active_map):
        raise ValueError("A tabela externa deve associar símbolos a códigos distintos de 5 bits")

    missing = set(symbol_list) - active_map.keys()
    if missing:
        raise ValueError(f"Símbolos sem código na tabela: {sorted(missing)!r}")

    counts = Counter(symbol_list)
    columns = [
        sum(count * int(active_map[sym][pos]) for sym, count in counts.items())
        for pos in range(5)
    ]
    total_symbols = len(symbol_list)
    one_fraction = sum(columns) / (5 * total_symbols)

    # Identifica eventual código compartilhado pela cauda quando allow_shared_tail=True.
    symbols_by_code: dict[str, list[str]] = {}
    for sym in counts:
        symbols_by_code.setdefault(active_map[sym], []).append(sym)
    tail_symbols = [
        sym for group in symbols_by_code.values() if len(group) > 1 for sym in group
    ]
    tail_occurrences = sum(counts[sym] for sym in tail_symbols)

    metadata = {
        "strategy": strategy,
        "mapping": active_map,
        "symbol_count": total_symbols,
        "distinct_symbols": len(counts),
        "bits_per_symbol": 5,
        "bit_order": "most_significant_first",
        "include_spaces": False,
        "space_count": 0,
        "one_fraction": one_fraction,
        "imbalance": abs(one_fraction - 0.5),
        "ones_per_bit_position": columns,
        "one_fraction_per_bit_position": [val / total_symbols for val in columns],
        "tail_distinct_symbols": len(tail_symbols),
        "tail_occurrences": tail_occurrences,
        "tail_fraction": tail_occurrences / total_symbols,
        "selection_origin": (
            "fixed_alphabetical_table" if strategy == "fixed" else "external_table"
        ),
    }
    return encode_with_map(symbol_list, active_map), metadata


def encode_corpus(
    corpus: PreparedCorpus,
    *,
    strategy: str = "fixed",
    mapping: Mapping[str, str] | None = None,
    include_spaces: bool = False,
    allow_shared_tail: bool = False,
) -> dict:
    """Codifica um PreparedCorpus em 5 bits preservando contagens e metadados."""
    if not corpus.tokens:
        raise ValueError("Corpus preparado vazio")
    if include_spaces and (strategy != "fixed" or corpus.symbol_tokens is not None):
        raise ValueError("Espaços opcionais exigem strategy='fixed' e caracteres comuns")

    symbols = corpus.symbols
    if strategy == "fixed" and corpus.symbol_tokens is None:
        bits = encode_five_bits(corpus.tokens, include_spaces=include_spaces)
        _, encoding = encode_symbols(symbols, strategy="fixed")
    else:
        bits, encoding = encode_symbols(
            symbols,
            strategy=strategy,
            mapping=mapping,
            allow_shared_tail=allow_shared_tail,
        )

    space_count = len(corpus.tokens) - 1 if include_spaces else 0
    codes = dict(encoding["mapping"])
    if include_spaces:
        codes[" "] = SPACE_FIVE_BIT_CODE
        size = len(bits) // 5
        columns = [
            sum(int(bits[offset]) for offset in range(pos, len(bits), 5))
            for pos in range(5)
        ]
        one_fraction = bits.count("1") / len(bits)
        encoding.update(
            symbol_count=size,
            distinct_symbols=len(set(symbols)) + int(space_count > 0),
            ones_per_bit_position=columns,
            one_fraction_per_bit_position=[val / size for val in columns],
            one_fraction=one_fraction,
            imbalance=abs(one_fraction - 0.5),
        )

    fixed_alphabet = _fixed_code_table_for_symbols(symbols)[1] if strategy == "fixed" else None
    encoding.update(
        alphabet=(
            fixed_alphabet + (" " if include_spaces else "")
            if fixed_alphabet is not None
            else None
        ),
        mapping=codes,
        include_spaces=include_spaces,
        space_count=space_count,
        character_count=len(symbols) + space_count,
        bit_count=len(bits),
        character_unit=(
            "atomic_symbol" if corpus.symbol_tokens is not None else "unicode_character"
        ),
    )
    return {"tokens": list(corpus.tokens), "bits": bits, "encoding": encoding}


def _codes_by_hamming_tier() -> dict[int, list[str]]:
    return {
        tier: [format(code, "05b") for code in range(32) if HAMMING_TIERS[code] == tier]
        for tier in (1, 3, 5)
    }


def _frequency_categories(
    symbols: Sequence[str],
) -> tuple[list[list[str]], list[int], list[str]]:
    """Mantém os 31 símbolos mais frequentes por ordem individual e fixa a cauda na 32ª posição."""
    counts = Counter(symbols)
    ranking = sorted(counts, key=lambda s: (-counts[s], s))
    head, tail = ranking[:31], ranking[31:]
    groups = [[s] for s in head] + ([tail] if tail else [])
    masses = [sum(counts[s] for s in group) for group in groups]
    return groups, masses, tail


def sample_code_table(
    symbols: Sequence[str],
    *,
    mode: str = "uniform",
    seed: int = 2007,
    shared_alphabet: Sequence[str] | None = None,
    code_pool: Sequence[str] | None = None,
) -> dict:
    """Sorteia uma tabela reprodutível de 5 bits por semente.

    Modos:
    - ``uniform``: embaralha livremente os códigos de 5 bits entre símbolos ou
      categorias. Com ``shared_alphabet``, a mesma tabela vale simultaneamente
      para todos os textos sob o alfabeto de 30 letras de Schinner.
    - ``frequency_rank``: usa 32 códigos sorteados na ordem de frequência;
      símbolos além do 31º compartilham o 32º código.
    - ``stratified_hamming``: ordena categorias por massa e embaralha códigos
      dentro dos estratos de peso de Hamming (2/3 uns, depois 1/4, depois 0/5).
    """
    symbol_list = list(symbols)
    if not symbol_list or any(not isinstance(s, str) or not s for s in symbol_list):
        raise ValueError("Use uma sequência não vazia de símbolos textuais não vazios")
    if mode not in VALID_SAMPLE_MODES:
        raise ValueError(f"Modo inválido: {mode!r}. Opções: {', '.join(VALID_SAMPLE_MODES)}")
    if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed deve ser um inteiro não negativo")

    rng = random.Random(int(seed))
    counts = Counter(symbol_list)
    total = len(symbol_list)
    tail: list[str] = []

    if mode == "frequency_rank":
        if shared_alphabet is not None or code_pool is not None:
            raise ValueError("frequency_rank usa os 32 códigos e ranking próprio do texto")
        ranking = sorted(counts, key=lambda s: (-counts[s], s))
        head, tail = ranking[:31], ranking[31:]
        pool = [format(i, "05b") for i in range(32)]
        rng.shuffle(pool)
        mapping = dict(zip(head, pool[:len(head)], strict=True))
        if tail:
            mapping.update({symbol: pool[31] for symbol in tail})
        pool_description = "frequency_rank_32_codes_tail_last"
    elif mode == "stratified_hamming":
        if shared_alphabet is not None:
            raise ValueError("shared_alphabet é suportado apenas no modo 'uniform'")
        groups, _, tail = _frequency_categories(symbol_list)
        tiers = _codes_by_hamming_tier()
        pool: list[str] = []
        for tier in (1, 3, 5):
            tier_codes = tiers[tier].copy()
            rng.shuffle(tier_codes)
            pool.extend(tier_codes)
        codes = pool[: len(groups)]
        mapping = {
            symbol: code
            for group, code in zip(groups, codes, strict=True)
            for symbol in group
        }
        pool_description = "hamming_tiers_2_3_then_1_4_then_0_5"
    else:
        if shared_alphabet is not None:
            alphabet = list(shared_alphabet)
            pool = (
                list(code_pool)
                if code_pool is not None
                else [format(i, "05b") for i in range(len(alphabet))]
            )
            if len(set(alphabet)) != len(alphabet) or len(pool) < len(alphabet):
                raise ValueError("shared_alphabet e code_pool incompatíveis")
            missing = set(symbol_list) - set(alphabet)
            if missing:
                raise ValueError(f"Símbolos fora de shared_alphabet: {sorted(missing)!r}")
            shuffled = pool.copy()
            rng.shuffle(shuffled)
            mapping = dict(zip(alphabet, shuffled[: len(alphabet)], strict=True))
            pool_description = f"uniform_shared_alphabet_{len(alphabet)}_from_{len(pool)}_codes"
        else:
            groups, _, tail = _frequency_categories(symbol_list)
            pool = (
                list(code_pool)
                if code_pool is not None
                else [format(i, "05b") for i in range(32)]
            )
            if len(pool) < len(groups):
                raise ValueError("code_pool menor que o número de categorias")
            shuffled = pool.copy()
            rng.shuffle(shuffled)
            codes = shuffled[: len(groups)]
            mapping = {
                symbol: code
                for group, code in zip(groups, codes, strict=True)
                for symbol in group
            }
            pool_description = f"uniform_per_corpus_{len(groups)}_from_{len(pool)}_codes"

    ones = sum(count * mapping[symbol].count("1") for symbol, count in counts.items())
    tail_occurrences = sum(counts[s] for s in tail)
    one_fraction = ones / (5 * total)
    return {
        "mode": mode,
        "seed": int(seed),
        "mapping": mapping,
        "pool_description": pool_description,
        "symbol_count": total,
        "distinct_symbols": len(counts),
        "tail_distinct_symbols": len(tail),
        "tail_occurrences": tail_occurrences,
        "tail_fraction": tail_occurrences / total,
        "one_fraction": one_fraction,
        "imbalance": abs(one_fraction - 0.5),
    }


def uniform_alphabet_and_pool(
    symbols: Sequence[str],
    *,
    has_atomic_tokens: bool = False,
) -> tuple[list[str] | None, list[str] | None]:
    """Resolve (shared_alphabet, code_pool) para modo 'uniform': Schinner (30), Aramaico (27/32) ou fallback."""
    if has_atomic_tokens:
        return None, None
    sym_set = set(symbols)
    if sym_set <= FIVE_BIT_CODES.keys():
        return list(SCHINNER_ALPHABET), list(FIVE_BIT_CODES.values())
    if sym_set <= ARAMAIC_FIVE_BIT_CODES.keys():
        return list(ARAMAIC_ALPHABET), [format(i, "05b") for i in range(32)]
    return None, None


def index_symbols(symbols: Sequence[str]) -> tuple[list[str], np.ndarray]:
    """Converte símbolos em vocabulário ordenado e vetor int32 de índices."""
    alphabet = sorted(set(symbols))
    lookup = {sym: idx for idx, sym in enumerate(alphabet)}
    ids = np.fromiter((lookup[sym] for sym in symbols), dtype=np.int32, count=len(symbols))
    return alphabet, ids


def mapping_to_step_table(alphabet: Sequence[str], mapping: Mapping[str, str]) -> np.ndarray:
    """Constrói matriz (K, 5) em int8 mapeando 0 -> -1 e 1 -> +1 por símbolo."""
    return np.asarray(
        [[1 if bit == "1" else -1 for bit in mapping[sym]] for sym in alphabet],
        dtype=np.int8,
    )
