"""Normalização, transliteração EVA/v101, segmentação chinesa e receitas."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from importlib.metadata import version
import logging
import math
from pathlib import Path
import platform
import re
import unicodedata

import yaml

from pfg.corpora import (
    PROJECT_ROOT,
    extract_eva_section_tokens,
    load_catalog,
    read_document,
)
from pfg.encoding import ARAMAIC_ALPHABET, SCHINNER_ALPHABET
from pfg.references import SCHINNER_CORPORA, TABLE2_SECTIONS

LIGATURES: dict[str, str] = {"æ": "ae", "œ": "oe"}
HAN_RUN = re.compile("([\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]+)")


@dataclass
class PreparedCorpus:
    """Corpus tokenizado e validado, pronto para codificação e análise."""

    tokens: list[str]
    locations: list[str]
    report: dict
    metadata: dict = field(default_factory=dict)
    symbol_tokens: list[list[str]] | None = None

    @property
    def symbols(self) -> list[str]:
        """Sequência linear de símbolos (caracteres ou glifos atômicos v101)."""
        if self.symbol_tokens is not None:
            return [symbol for word in self.symbol_tokens for symbol in word]
        return list("".join(self.tokens))

    @property
    def token_count(self) -> int:
        return len(self.tokens)

    @property
    def type_count(self) -> int:
        return len(set(self.tokens))

    @property
    def symbol_count(self) -> int:
        if self.symbol_tokens is not None:
            return sum(len(word) for word in self.symbol_tokens)
        return sum(len(token) for token in self.tokens)

    @property
    def walk_length(self) -> int:
        """Comprimento N = 5*símbolos + 1 da caminhada de Schinner sem espaços."""
        return 5 * self.symbol_count + 1


# ---------------------------------------------------------------------------
# Normalização de textos naturais e romanização Pinyin
# ---------------------------------------------------------------------------


def normalize_text(
    text: str,
    *,
    profile: str = "unicode",
    punctuation: str = "split",
    numbers: str = "keep",
    fold_accents: bool | None = None,
) -> tuple[list[str], dict[str, int]]:
    """Normaliza caixa, pontuação, algarismos e acentos de um texto natural."""
    if profile not in {"unicode", "schinner", "aramaic"}:
        raise ValueError(f"Perfil desconhecido: {profile!r}")
    if punctuation not in {"split", "delete"} or numbers not in {"keep", "drop"}:
        raise ValueError("Use punctuation='split'/'delete' e numbers='keep'/'drop'")
    if fold_accents is None:
        fold_accents = profile in {"schinner", "aramaic"}

    counts = {
        "punctuation_removed": 0,
        "digits_removed": 0,
        "ligatures_expanded": 0,
        "accents_folded": 0,
    }
    output: list[str] = []
    for char in unicodedata.normalize("NFC", text.lower()):
        category = unicodedata.category(char)
        if char.isspace():
            output.append(" ")
        elif char.isdecimal():
            if numbers == "drop":
                counts["digits_removed"] += 1
                output.append(" ")
            else:
                output.append(char)
        elif char.isalpha() or category.startswith("M"):
            replacement = char
            if profile == "schinner" and char in LIGATURES:
                replacement = LIGATURES[char]
                counts["ligatures_expanded"] += 1
            elif fold_accents and (profile != "schinner" or char not in SCHINNER_ALPHABET):
                replacement = "".join(
                    part
                    for part in unicodedata.normalize("NFD", char)
                    if not unicodedata.category(part).startswith("M")
                )
                counts["accents_folded"] += int(replacement != char)
            output.append(replacement)
        elif category[0] in {"P", "S"}:
            counts["punctuation_removed"] += 1
            output.append(" " if punctuation == "split" else "")
        else:
            raise ValueError(f"Caractere de controle ou formato inesperado: {char!r}")

    tokens = "".join(output).split()
    if profile == "schinner":
        unsupported = sorted(set("".join(tokens)) - set(SCHINNER_ALPHABET))
        if unsupported:
            raise ValueError(f"Caracteres fora do alfabeto de Schinner: {unsupported!r}")
    elif profile == "aramaic":
        unsupported = sorted(set("".join(tokens)) - set(ARAMAIC_ALPHABET))
        if unsupported:
            raise ValueError(f"Caracteres fora do alfabeto aramaico de 27 símbolos: {unsupported!r}")
    return tokens, counts


def romanize_pinyin(text: str) -> str:
    """Converte blocos Han em pinyin sem tons separado por sílaba."""
    from pypinyin import Style, lazy_pinyin

    def unknown_han(characters: str):
        raise ValueError(f"Caracteres sem leitura pinyin: {characters!r}")

    output: list[str] = []
    for part in HAN_RUN.split(text):
        if HAN_RUN.fullmatch(part):
            syllables = lazy_pinyin(part, style=Style.NORMAL, v_to_u=True, errors=unknown_han)
            output.extend(syllables)
        elif part.strip():
            output.append(part.strip())
    return " ".join(output)


class PinyinSegmenter:
    """Segmentação lexical chinesa preservando as leituras pinyin originais."""

    VALID_METHODS = {"maximum", "reverse_maximum", "jieba", "jieba_simplified"}

    def __init__(
        self,
        *,
        method: str = "jieba",
        dictionary: str | Path | None = None,
        expected_sha256: str | None = None,
        max_word_length: int | None = None,
    ) -> None:
        if method not in self.VALID_METHODS:
            raise ValueError(f"Segmentação desconhecida: {method!r}")
        if max_word_length is not None and (
            isinstance(max_word_length, bool)
            or not isinstance(max_word_length, int)
            or max_word_length < 1
        ):
            raise ValueError("max_word_length deve ser inteiro positivo")

        self.method = method
        self.max_word_length = max_word_length
        self.converter = None
        self.tokenizer = None

        import jieba

        jieba.setLogLevel(logging.WARNING)
        dict_path = (
            Path(dictionary)
            if dictionary is not None
            else Path(jieba.__file__).parent / "dict.txt"
        )
        self.dictionary = dict_path
        raw = self.dictionary.read_bytes()
        digest = sha256(raw).hexdigest()
        if expected_sha256 is not None and expected_sha256 != digest:
            raise ValueError("SHA-256 divergente do dicionário chinês")

        self.words = {
            line.split()[0]
            for line in raw.decode("utf-8-sig").splitlines()
            if line.strip()
        }
        self.maximum = max_word_length or max(len(word) for word in self.words)
        self.report: dict = {
            "method": method,
            "dictionary_sha256": digest,
            "dictionary_path": str(self.dictionary.resolve()),
            "hmm": False,
            "max_word_length": max_word_length,
            "historical_equivalence": False,
            "readings": "original_han_before_segmentation",
        }

        if method.startswith("jieba"):
            self.tokenizer = jieba.Tokenizer(str(self.dictionary.resolve()))
            self.tokenizer.initialize()
            if max_word_length is not None:
                for word in list(self.tokenizer.FREQ):
                    if len(word) > max_word_length:
                        self.tokenizer.FREQ[word] = 0
            self.report["jieba_version"] = version("jieba")

        if method == "jieba_simplified":
            from opencc import OpenCC

            self.converter = OpenCC("t2s")
            self.report["opencc_version"] = version("opencc-python-reimplemented")

    def segment(self, text: str) -> list[str]:
        """Segmenta um bloco Han contínuo em palavras sem alterar os caracteres originais."""
        if self.tokenizer is not None:
            converted = self.converter.convert(text) if self.converter else text
            if len(converted) != len(text):
                raise ValueError("A conversão t2s mudou o comprimento do trecho Han")
            pieces = list(self.tokenizer.cut(converted, HMM=False))
            result: list[str] = []
            start = 0
            for piece in pieces:
                end = start + len(piece)
                result.append(text[start:end])
                start = end
        elif self.method == "reverse_maximum":
            result = []
            end = len(text)
            while end:
                word = next(
                    (
                        text[start:end]
                        for start in range(max(0, end - self.maximum), end)
                        if text[start:end] in self.words
                    ),
                    text[end - 1 : end],
                )
                result.append(word)
                end -= len(word)
            result.reverse()
        else:
            result = []
            start = 0
            while start < len(text):
                word = next(
                    (
                        text[start:end]
                        for end in range(min(len(text), start + self.maximum), start, -1)
                        if text[start:end] in self.words
                    ),
                    text[start : start + 1],
                )
                result.append(word)
                start += len(word)

        if "".join(result) != text or any(not piece for piece in result):
            raise ValueError("A segmentação não reconstrói o trecho Han original")
        return result

    def romanize(self, text: str) -> str:
        """Calcula pinyin sobre o Han original e agrupa sílabas pelas palavras segmentadas."""
        from pypinyin import Style, lazy_pinyin

        def unknown_han(chars: str):
            raise ValueError(f"Caracteres sem leitura pinyin: {chars!r}")

        output: list[str] = []
        for chunk in HAN_RUN.split(text):
            if HAN_RUN.fullmatch(chunk):
                readings = lazy_pinyin(chunk, style=Style.NORMAL, v_to_u=True, errors=unknown_han)
                if len(readings) != len(chunk):
                    raise ValueError("Leituras pinyin não se alinham aos caracteres Han")
                start = 0
                for word in self.segment(chunk):
                    end = start + len(word)
                    output.append("".join(readings[start:end]))
                    start = end
            elif chunk.strip():
                output.append(chunk.strip())
        return " ".join(output)


# ---------------------------------------------------------------------------
# Transliteração EVA e v101 (STA -> EVA básica e modo nativo)
# ---------------------------------------------------------------------------


def read_bitrans_table(path: Path) -> list[tuple[str, str]]:
    """Lê pares (coluna_1, coluna_2) de um arquivo de regras Bitrans (.bit)."""
    pairs: list[tuple[str, str]] = []
    for number, raw_line in enumerate(path.read_text(encoding="ascii").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#") or "(comment)" in line:
            continue
        fields = line.split()
        if len(fields) != 2:
            raise ValueError(f"Regra Bitrans inválida em {path}:{number}: {line!r}")
        pairs.append((fields[0], fields[1]))
    if not pairs:
        raise ValueError(f"Tabela Bitrans vazia: {path}")
    return pairs


def load_v101_mapping(v101_rules: Path, eva_rules: Path) -> dict[str, str]:
    """Compõe a tabela v101 -> STA -> EVA básica a partir dos arquivos Bitrans."""
    sta_to_eva: dict[str, str] = {}
    for sta, target in read_bitrans_table(eva_rules):
        if sta in sta_to_eva and sta_to_eva[sta] != target:
            raise ValueError(f"Regras EVA conflitantes para o símbolo STA {sta!r}")
        sta_to_eva[sta] = target

    mapping: dict[str, str] = {}
    for sta, source in read_bitrans_table(v101_rules):
        if len(sta) % 2:
            raise ValueError(f"Sequência STA inválida para {source!r}: {sta!r}")
        parts: list[str] = []
        for position in range(0, len(sta), 2):
            symbol = sta[position : position + 2]
            if symbol not in sta_to_eva:
                raise ValueError(f"Símbolo STA sem regra EVA: {symbol!r}")
            parts.append(sta_to_eva[symbol])
        target = "".join(parts).lower()
        if not re.fullmatch(r"[a-z?]+", target):
            raise ValueError(f"Regra EVA inválida para {source!r}: {target!r}")
        if source in mapping and mapping[source] != target:
            raise ValueError(f"Regras conflitantes para o símbolo v101 {source!r}")
        mapping[source] = target
    return mapping


def convert_v101_token(token: str, mapping: dict[str, str]) -> str:
    """Converte um token v101 em EVA básica pelo maior prefixo compatível."""
    if "" in mapping:
        raise ValueError("Uma regra v101 não pode ter origem vazia")
    symbols = sorted(mapping, key=len, reverse=True)
    parts: list[str] = []
    position = 0
    while position < len(token):
        source = next((sym for sym in symbols if token.startswith(sym, position)), None)
        if source is None:
            raise ValueError(
                f"Símbolo v101 sem regra no token {token!r}, posição {position}: {token[position:]!r}"
            )
        target = mapping[source].lower()
        if not re.fullmatch(r"[a-z?]+", target):
            raise ValueError(f"Regra EVA inválida para {source!r}: {target!r}")
        parts.append(target)
        position += len(source)
    return "".join(parts)


def tokenize_transcription(
    text: str,
    alphabet: str,
    *,
    uncertainty: str = "error",
    alternatives: str = "first",
    mapping: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, int]]:
    """Tokeniza uma linha IVTFF/EVMT em EVA básica (nativa EVA ou convertida de v101)."""
    if alphabet not in {"eva", "v101"}:
        raise ValueError(f"Alfabeto inválido: {alphabet!r}")
    if uncertainty not in {"error", "drop_token", "strip_characters"}:
        raise ValueError(f"Política de incerteza inválida: {uncertainty!r}")
    if alternatives not in {"first", "error"}:
        raise ValueError(f"Política de alternativas inválida: {alternatives!r}")
    if alphabet == "v101" and uncertainty == "strip_characters":
        raise ValueError("strip_characters aplica-se apenas a transcrições EVA")
    if alphabet == "v101" and mapping is None:
        raise ValueError("A tokenização v101 -> EVA exige um dicionário de conversão")

    counts = {
        "incomplete_tokens_preserved": 0,
        "unsupported_markers_removed": 0,
        "placeholders_removed": 0,
        "alternatives_resolved": 0,
        "tokens_dropped": 0,
        "uncertain_tokens_dropped": 0,
        "uncertain_characters": 0,
        "extended_tokens_dropped": 0,
        "untranscribed_tokens_dropped": 0,
        "illegible_codes_normalized": 0,
        "ligatures_unwrapped": 0,
        "gaps_separated": 0,
        "comments_removed": 0,
        "metadata_markers_removed": 0,
        "paragraph_markers_removed": 0,
    }

    def inline_marker(match: re.Match[str]) -> str:
        marker = match.group(0)
        if marker in {"<->", "<~>"}:
            counts["gaps_separated"] += 1
            return "."
        if marker in {"<%>", "<$>"}:
            counts["paragraph_markers_removed"] += 1
            return "."
        if re.fullmatch(r"<![^\r\n]*>", marker):
            counts["comments_removed"] += 1
            return ""
        if re.fullmatch(r"<@[A-Z]=[A-Za-z0-9@]>", marker):
            counts["metadata_markers_removed"] += 1
            return ""
        raise ValueError(f"Marcador inline desconhecido ou inválido: {marker!r}")

    text = re.sub(r"<[^<>]*>", inline_marker, text)

    def choose_alternative(match: re.Match[str]) -> str:
        readings = match.group(1).split(":")
        if len(readings) < 2 or not all(readings):
            raise ValueError(f"Grupo de alternativas inválido: {match.group(0)!r}")
        if alternatives == "error":
            raise ValueError(f"Leitura com alternativas: {match.group(0)!r}")
        counts["alternatives_resolved"] += 1
        return readings[0]

    text = re.sub(r"\[([^\[\]]*)\]", choose_alternative, text)
    counts["ligatures_unwrapped"] = len(re.findall(r"\{[^{}]*\}", text))
    text = re.sub(r"\{([^{}]*)\}", r"\1", text)
    if any(symbol in text for symbol in "<>[]{}"):
        raise ValueError(f"Markup inválido ou não suportado: {text!r}")

    if alphabet == "eva":
        counts["placeholders_removed"] = text.count("!")
        text = text.replace("!", "")
    text = text.strip().rstrip("-=")
    if alphabet == "eva":
        counts["gaps_separated"] += text.count("-")

    tokens: list[str] = []
    separators = r"[.,\s-]+" if alphabet == "eva" else r"[.,\s]+"
    for raw in re.split(separators, text):
        if not raw:
            continue
        extended = False
        untranscribed = False
        if alphabet == "v101":
            assert mapping is not None
            token = convert_v101_token(raw, mapping)
            uncertain = token.count("?")
        else:
            token = raw.lower()
            counts["illegible_codes_normalized"] += token.count("&*")
            token = token.replace("&*", "**")
            if not re.fullmatch(r"(?:[a-z?*%]|&[0-9]{3};|')+", token):
                raise ValueError(f"Símbolo EVA sem regra no token {raw!r}")
            extended = bool(re.search(r"&[0-9]{3};|'", token))
            untranscribed = "%" in token
            uncertain = token.count("?") + token.count("*")

        if uncertain or extended or untranscribed:
            if uncertainty == "error":
                raise ValueError(
                    f"Texto incerto, estendido ou não transcrito no token {raw!r}: {token!r}"
                )
            if uncertainty == "strip_characters":
                counts["uncertain_characters"] += uncertain
                cleaned = re.sub(r"&[0-9]{3};|[?*%']", "", token)
                counts["unsupported_markers_removed"] += len(
                    re.findall(r"&[0-9]{3};|[?*%']", token)
                )
                if cleaned:
                    tokens.append(cleaned)
                    counts["incomplete_tokens_preserved"] += 1
                else:
                    counts["tokens_dropped"] += 1
                continue
            counts["tokens_dropped"] += 1
            counts["uncertain_tokens_dropped"] += int(bool(uncertain))
            counts["uncertain_characters"] += uncertain
            counts["extended_tokens_dropped"] += int(extended)
            counts["untranscribed_tokens_dropped"] += int(untranscribed)
        elif token:
            tokens.append(token)
    return tokens, counts


def tokenize_native_v101(
    text: str,
    vocabulary: Sequence[str],
    *,
    uncertainty: str = "drop_token",
    alternatives: str = "first",
) -> tuple[list[list[str]], dict[str, int]]:
    """Tokeniza uma linha v101 diretamente em símbolos atômicos (ASCII ou @NNN;)."""
    if uncertainty not in {"error", "drop_token"} or alternatives not in {"first", "error"}:
        raise ValueError("Política nativa v101 inválida")
    if not vocabulary or any(not isinstance(s, str) or not s for s in vocabulary):
        raise ValueError("Vocabulário nativo v101 inválido")

    counts = {"tokens_dropped": 0, "uncertain_characters": 0, "alternatives_resolved": 0}

    def inline_marker(match: re.Match[str]) -> str:
        marker = match.group(0)
        if marker in {"<->", "<~>", "<%>", "<$>"}:
            return "."
        if re.fullmatch(r"<![^\r\n]*>|<@[A-Z]=[A-Za-z0-9@]>", marker):
            return ""
        raise ValueError(f"Marcador inline desconhecido: {marker!r}")

    text = re.sub(r"<[^<>]*>", inline_marker, text)

    def choose_alternative(match: re.Match[str]) -> str:
        readings = match.group(1).split(":")
        if len(readings) < 2 or not all(readings):
            raise ValueError("Grupo de alternativas inválido")
        if alternatives == "error":
            raise ValueError("Leitura com alternativas")
        counts["alternatives_resolved"] += 1
        return readings[0]

    text = re.sub(r"\[([^\[\]]*)\]", choose_alternative, text)
    text = re.sub(r"\{([^{}]*)\}", r"\1", text)
    if any(symbol in text for symbol in "<>[]{}"):
        raise ValueError("Markup inválido na transcrição v101")

    atomic_vocab = {
        atom
        for sequence in vocabulary
        for atom in re.findall(r"@[0-9]{3};|.", sequence)
    } | {"?"}

    result: list[list[str]] = []
    for token in re.split(r"[.,\s]+", text.strip().rstrip("-=")):
        if not token:
            continue
        position = 0
        symbols: list[str] = []
        while position < len(token):
            escape = re.match(r"@[0-9]{3};", token[position:])
            symbol = escape.group(0) if escape else token[position]
            if symbol not in atomic_vocab:
                raise ValueError(f"Símbolo v101 sem definição: {token[position:]!r}")
            symbols.append(symbol)
            position += len(symbol)
        if "?" in symbols:
            if uncertainty == "error":
                raise ValueError("Texto incerto no token v101 nativo")
            counts["tokens_dropped"] += 1
            counts["uncertain_characters"] += symbols.count("?")
        else:
            result.append(symbols)
    return result, counts


# ---------------------------------------------------------------------------
# Pipeline de pré-processamento e carregamento declarativo de receitas
# ---------------------------------------------------------------------------


def preprocess_file(
    path: str | Path,
    *,
    source_format: str = "text",
    profile: str = "unicode",
    book: str | None = None,
    fraction: float = 1.0,
    punctuation: str = "split",
    numbers: str = "keep",
    fold_accents: bool | None = None,
    pinyin: bool = False,
    uncertainty: str = "error",
    alternatives: str = "first",
    v101_rules: tuple[Path, Path] | None = None,
    expected_sha256: str | None = None,
    transliteration: str = "eva",
    pinyin_segmentation: str = "syllable",
    pinyin_dictionary: Path | None = None,
    pinyin_dictionary_sha256: str | None = None,
    pinyin_max_word_length: int | None = None,
) -> PreparedCorpus:
    """Lê, valida SHA-256, normaliza/tokeniza e aplica o recorte de fração."""
    if transliteration not in {"eva", "native"} or (
        transliteration == "native" and source_format != "v101"
    ):
        raise ValueError("transliteration='native' exige source_format='v101'")
    if transliteration == "native" and profile == "schinner":
        raise ValueError("v101 nativa exige profile='unicode'; seus glifos não são letras EVA")
    if uncertainty not in {"error", "drop_token", "strip_characters"}:
        raise ValueError(f"Política de incerteza inválida: {uncertainty!r}")
    if uncertainty == "strip_characters" and source_format != "eva":
        raise ValueError("uncertainty='strip_characters' aplica-se exclusivamente a source_format='eva'")
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("fraction deve ser maior que zero e menor ou igual a 1")
    if profile not in {"unicode", "schinner", "aramaic"}:
        raise ValueError(f"Perfil desconhecido: {profile!r}")
    if pinyin and source_format in {"eva", "v101"}:
        raise ValueError("Pinyin não se aplica às transcrições Voynich")
    if fold_accents is None:
        fold_accents = profile in {"schinner", "aramaic"} and source_format not in {"eva", "v101"}

    resolved_path = Path(path).resolve()
    source_hash = sha256(resolved_path.read_bytes()).hexdigest()
    if expected_sha256 is not None and source_hash != expected_sha256:
        raise ValueError(f"SHA-256 divergente do catálogo: {resolved_path}")

    segmenter: PinyinSegmenter | None = None
    if pinyin_segmentation != "syllable":
        if not pinyin:
            raise ValueError("Segmentação chinesa exige pinyin=True")
        segmenter = PinyinSegmenter(
            method=pinyin_segmentation,
            dictionary=pinyin_dictionary,
            expected_sha256=pinyin_dictionary_sha256,
            max_word_length=pinyin_max_word_length,
        )
    elif (
        pinyin_dictionary is not None
        or pinyin_dictionary_sha256 is not None
        or pinyin_max_word_length is not None
    ):
        raise ValueError("Opções de dicionário chinês exigem segmentação por palavras")

    mapping: dict[str, str] | None = None
    vocabulary: list[str] | None = None
    rule_hashes: dict[str, str] = {}
    if source_format == "v101":
        if v101_rules is None:
            rules_dir = PROJECT_ROOT / "data/external/voynich/bitrans"
            v101_rules = (rules_dir / "STA-v101_def.bit", rules_dir / "STA-Eva_Bint.bit")
        if transliteration == "native":
            vocabulary = [symbol for _, symbol in read_bitrans_table(v101_rules[0])]
            used_rules = v101_rules[:1]
        else:
            mapping = load_v101_mapping(*v101_rules)
            used_rules = v101_rules
        rule_hashes = {
            str(rule.resolve()): sha256(rule.read_bytes()).hexdigest() for rule in used_rules
        }

    document = read_document(resolved_path, source_format, book=book)
    units = document.units
    tokens: list[str] = []
    symbol_tokens: list[list[str]] | None = [] if vocabulary is not None else None
    complete_tokens: list[str] = []
    locations: list[str] = []
    changes: Counter[str] = Counter()
    transcription_changes: list[dict] = []

    for unit in units:
        try:
            if vocabulary is not None:
                assert symbol_tokens is not None
                unit_symbols, counts = tokenize_native_v101(
                    unit.text,
                    vocabulary,
                    uncertainty=uncertainty,
                    alternatives=alternatives,
                )
                symbol_tokens.extend(unit_symbols)
                unit_tokens = ["".join(word) for word in unit_symbols]
                if any(counts.values()):
                    transcription_changes.append({"location": unit.location, "counts": counts})
            elif source_format in {"eva", "v101"}:
                unit_tokens, counts = tokenize_transcription(
                    unit.text,
                    source_format,
                    uncertainty=uncertainty,
                    alternatives=alternatives,
                    mapping=mapping,
                )
                if uncertainty == "strip_characters":
                    complete, _ = tokenize_transcription(
                        unit.text,
                        source_format,
                        uncertainty="drop_token",
                        alternatives=alternatives,
                        mapping=mapping,
                    )
                    complete_tokens.extend(complete)
                if any(counts.values()):
                    transcription_changes.append({"location": unit.location, "counts": counts})
            else:
                text = (
                    segmenter.romanize(unit.text)
                    if segmenter is not None
                    else (romanize_pinyin(unit.text) if pinyin else unit.text)
                )
                unit_tokens, counts = normalize_text(
                    text,
                    profile=profile,
                    punctuation=punctuation,
                    numbers=numbers,
                    fold_accents=fold_accents,
                )
        except (ValueError, RuntimeError) as exc:
            raise ValueError(f"{resolved_path.name}:{unit.location}: {exc}") from exc

        tokens.extend(unit_tokens)
        locations.extend([unit.location] * len(unit_tokens))
        changes.update(counts)

    before_sampling = len(tokens)
    selected = math.floor(before_sampling * fraction)
    tokens = tokens[:selected]
    locations = locations[:selected]
    if symbol_tokens is not None:
        symbol_tokens = symbol_tokens[:selected]
    if not tokens:
        raise ValueError("A preparação não produziu tokens; confira texto, regras e fraction")

    char_count = sum(
        len(word) for word in (symbol_tokens if symbol_tokens is not None else tokens)
    )
    report: dict = {
        "pipeline_version": 4,
        "python_version": platform.python_version(),
        "source_path": str(resolved_path),
        "source_sha256": source_hash,
        "source_format": source_format,
        "profile": profile,
        "options": {
            "book": book,
            "fraction": fraction,
            "punctuation": punctuation,
            "numbers": numbers,
            "fold_accents": fold_accents,
            "pinyin": pinyin,
            "pinyin_segmentation": pinyin_segmentation if pinyin else None,
            "pinyin_max_word_length": pinyin_max_word_length if pinyin else None,
            "uncertainty": uncertainty,
            "alternatives": alternatives,
            "transliteration": transliteration,
        },
        "token_unit": (
            "segmented_pinyin_word"
            if segmenter is not None
            else ("pinyin_syllable" if pinyin else "token")
        ),
        "segmentation": segmenter.report if segmenter is not None else None,
        "pypinyin_version": version("pypinyin") if pinyin else None,
        "rule_sha256": rule_hashes,
        "input_unit_count": len(units),
        "sampling_unit": "token",
        "tokens_before_sampling": before_sampling,
        "tokens_removed_by_sampling": before_sampling - selected,
        "token_count": len(tokens),
        "unique_token_count": len(set(tokens)),
        "character_count": char_count,
        "walk_length": 5 * char_count + 1,
        "unicode_codepoint_count": sum(len(token) for token in tokens),
        "character_unit": (
            "native_v101_symbol" if symbol_tokens is not None else "unicode_character"
        ),
        "transliteration_conversion": "v101_to_STA_to_EVA" if mapping is not None else None,
        "changes_scope": "before_sampling",
        "changes": dict(changes),
        "transcription_changes": transcription_changes,
        "five_bit_alphabet": (
            SCHINNER_ALPHABET
            if profile == "schinner"
            else (ARAMAIC_ALPHABET if profile == "aramaic" else None)
        ),
    }
    if uncertainty == "strip_characters":
        complete_selected = complete_tokens[: math.floor(len(complete_tokens) * fraction)]
        report["complete_token_statistics"] = {
            "token_count": len(complete_selected),
            "unique_token_count": len(set(complete_selected)),
            "character_count": sum(len(t) for t in complete_selected),
        }
    return PreparedCorpus(tokens, locations, report, document.metadata, symbol_tokens)


def load_corpus(
    name: str,
    *,
    recipe: str = "calibrated",
    project_root: Path = PROJECT_ROOT,
    recipes_path: Path | None = None,
    **overrides,
) -> PreparedCorpus:
    """Carrega e prepara um corpus cadastrado em configs/recipes.yaml.

    Presets disponíveis em cada receita (``literal`` ou ``calibrated``):
    ``eva``, ``vulgate``, ``luther``, ``alice``, ``chinese``, ``v101_eva``, ``v101_native``.
    O atalho ``v101`` aponta para ``v101_native`` em ``calibrated`` e ``v101_eva`` em ``literal``
    (salvo se ``transliteration`` for sobrescrito).
    """
    yaml_path = recipes_path or (project_root / "configs/recipes.yaml")
    all_recipes = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(all_recipes, dict) or recipe not in all_recipes:
        raise ValueError(
            f"Receita desconhecida: {recipe!r}. Opções: {', '.join(all_recipes or ())}"
        )

    presets = all_recipes[recipe]
    resolved_name = name
    if name == "v101":
        requested_translit = overrides.get("transliteration")
        if requested_translit == "eva":
            resolved_name = "v101_eva"
        elif requested_translit == "native":
            resolved_name = "v101_native"
        else:
            resolved_name = "v101_native" if recipe == "calibrated" else "v101_eva"

    if resolved_name not in presets:
        raise ValueError(
            f"Corpus desconhecido: {name!r}. Opções: {', '.join(presets)}"
        )

    options = dict(presets[resolved_name])
    catalog = load_catalog(options.pop("catalog"), project_root=project_root)
    if catalog["source_format"] is not None:
        options["source_format"] = catalog["source_format"]
    options.update(overrides)

    if options.get("source_format") == "v101" and "v101_rules" not in options:
        rules_dir = project_root / "data/external/voynich/bitrans"
        options["v101_rules"] = (
            rules_dir / "STA-v101_def.bit",
            rules_dir / "STA-Eva_Bint.bit",
        )

    corpus = preprocess_file(
        catalog["local_path"],
        expected_sha256=catalog["sha256"],
        **options,
    )
    corpus.report.update(
        source_id=catalog["id"],
        source_version=catalog["version"],
        recipe=recipe,
        preset=resolved_name,
    )
    if catalog["original_sha256"] is not None:
        corpus.report["catalog_original_sha256"] = catalog["original_sha256"]
        corpus.report["catalog_original_path"] = catalog["original_path"]
    return corpus


def load_all_corpora(
    *,
    recipe: str = "calibrated",
    corpora: Sequence[str] = SCHINNER_CORPORA,
    project_root: Path = PROJECT_ROOT,
    recipes_path: Path | None = None,
) -> dict[str, PreparedCorpus]:
    """Carrega em dicionário os corpora solicitados sob uma mesma receita."""
    return {
        name: load_corpus(
            name,
            recipe=recipe,
            project_root=project_root,
            recipes_path=recipes_path,
        )
        for name in corpora
    }


def slice_eva_section(eva_corpus: PreparedCorpus, section_name: str) -> PreparedCorpus:
    """Recorta uma seção da Tabela 2 preservando tokens, localizações e símbolos atômicos."""
    if section_name not in TABLE2_SECTIONS:
        raise ValueError(f"Seção desconhecida da Tabela 2: {section_name!r}")
    low, high = TABLE2_SECTIONS[section_name]["folios"]
    selected_indices: list[int] = []
    for idx, location in enumerate(eva_corpus.locations):
        if location.startswith("<fRos."):
            continue
        match = re.match(r"<f(\d+)", location)
        if match is None:
            raise ValueError(f"Locus sem fólio numérico: {location!r}")
        if low <= int(match.group(1)) <= high:
            selected_indices.append(idx)
    if not selected_indices:
        raise ValueError(f"Seção {section_name!r} não contém tokens")

    tokens = [eva_corpus.tokens[i] for i in selected_indices]
    locations = [eva_corpus.locations[i] for i in selected_indices]
    symbol_tokens = (
        [eva_corpus.symbol_tokens[i] for i in selected_indices]
        if eva_corpus.symbol_tokens is not None
        else None
    )
    symbol_count = (
        sum(len(st) for st in symbol_tokens)
        if symbol_tokens is not None
        else sum(len(token) for token in tokens)
    )
    section_report = {
        **eva_corpus.report,
        "section": section_name,
        "token_count": len(tokens),
        "unique_token_count": len(set(tokens)),
        "character_count": symbol_count,
        "symbol_count": symbol_count,
        "walk_length": 5 * symbol_count + 1,
    }
    section_metadata = {**eva_corpus.metadata, "section": section_name}
    return PreparedCorpus(
        tokens=tokens,
        locations=locations,
        report=section_report,
        metadata=section_metadata,
        symbol_tokens=symbol_tokens,
    )


def truncate_corpus(
    corpus: PreparedCorpus,
    *,
    max_tokens: int | None = None,
    start_token: int = 0,
) -> PreparedCorpus:
    """Trunca um PreparedCorpus para uma janela contígua de tokens preservando metadados."""
    if start_token < 0:
        raise ValueError("start_token deve ser >= 0")
    total = len(corpus.tokens)
    if start_token >= total:
        raise ValueError(f"start_token ({start_token}) >= total de tokens ({total})")
    end_token = total if max_tokens is None else min(total, start_token + int(max_tokens))
    if max_tokens is not None and int(max_tokens) < 1:
        raise ValueError("max_tokens deve ser >= 1")
    if end_token <= start_token:
        raise ValueError("A janela de truncamento resultou em zero tokens")

    tokens = list(corpus.tokens[start_token:end_token])
    locations = (
        list(corpus.locations[start_token:end_token])
        if len(corpus.locations) == total
        else list(corpus.locations)
    )
    symbol_tokens = (
        [list(word) for word in corpus.symbol_tokens[start_token:end_token]]
        if corpus.symbol_tokens is not None
        else None
    )
    char_count = (
        sum(len(word) for word in symbol_tokens)
        if symbol_tokens is not None
        else sum(len(tok) for tok in tokens)
    )
    new_report = {
        **corpus.report,
        "token_count": len(tokens),
        "unique_token_count": len(set(tokens)),
        "character_count": char_count,
        "walk_length": 5 * char_count + 1,
        "truncated_start_token": int(start_token),
        "truncated_end_token": int(end_token),
        "original_token_count": total,
    }
    return PreparedCorpus(
        tokens=tokens,
        locations=locations,
        report=new_report,
        metadata={
            **corpus.metadata,
            "truncated": True,
            "truncated_start_token": int(start_token),
            "truncated_end_token": int(end_token),
        },
        symbol_tokens=symbol_tokens,
    )
