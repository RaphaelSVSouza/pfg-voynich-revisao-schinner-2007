"""Valores de referência publicados por Schinner (2007) e metadados visuais."""

from __future__ import annotations

SCHINNER_CORPORA: tuple[str, ...] = ("eva", "vulgate", "luther", "alice", "chinese")
ALL_PRESETS: tuple[str, ...] = (
    "eva",
    "vulgate",
    "luther",
    "alice",
    "chinese",
    "idra_rabba",
    "v101_eva",
    "v101_native",
)

# Schinner (2007), Cryptologia 31:2, p. 97 — Tabela 1.
TABLE1_LEXICAL: dict[str, dict[str, int]] = {
    "eva": {"tokens": 36_000, "types": 7_000},
    "vulgate": {"tokens": 25_000, "types": 6_000},
    "luther": {"tokens": 35_000, "types": 4_000},
    "alice": {"tokens": 26_000, "types": 3_000},
    "chinese": {"tokens": 34_000, "types": 2_000},
}

# Schinner (2007), Cryptologia 31:2, p. 99 — Tabela 2.
TABLE2_SECTIONS: dict[str, dict] = {
    "all": {
        "folios": (1, 116),
        "walk_length": 954_456,
        "amplitude": 0.131,
        "exponent": 0.846,
        "crossover": 356,
        "currier_language": "A+B",
    },
    "herbal": {
        "folios": (1, 66),
        "walk_length": 272_896,
        "amplitude": 0.243,
        "exponent": 0.768,
        "crossover": 196,
        "currier_language": "A",
    },
    "astrological": {
        "folios": (67, 73),
        "walk_length": 74_721,
        "amplitude": 0.396,
        "exponent": 0.659,
        "crossover": 339,
        "currier_language": "?",
    },
    "biological": {
        "folios": (75, 84),
        "walk_length": 172_096,
        "amplitude": 0.161,
        "exponent": 0.762,
        "crossover": 1_065,
        "currier_language": "B",
    },
    "pharmaceutical": {
        "folios": (87, 102),
        "walk_length": 99_176,
        "amplitude": 0.314,
        "exponent": 0.706,
        "crossover": 277,
        "currier_language": "A",
    },
    "recipes": {
        "folios": (103, 116),
        "walk_length": 282_536,
        "amplitude": 0.182,
        "exponent": 0.738,
        "crossover": 1_285,
        "currier_language": "B",
    },
}

# Schinner (2007), Cryptologia 31:2, p. 101 — legenda da Figura 3 (Eq. 12).
FIGURE3_SIMILAR_FIT: dict[str, float] = {
    "max_dissimilarity": 30.0,
    "a": 3.5618,
    "b": 0.1534,
    "q": 0.9885,
}

# Schinner (2007), Cryptologia 31:2, p. 105 — Tabela 3 (Eq. 13).
TABLE3_SELECTED: dict[str, dict] = {
    "begins_q": {
        "label": "Token inicia com <q>",
        "alpha": 0.50275,
        "p1": 0.28531,
        "p2": 0.10482,
        "crossover": 4.5,
    },
    "contains_cGh": {
        "label": "Token contém <cΓh>",
        "alpha": 0.58879,
        "p1": 0.12189,
        "p2": 0.03196,
        "crossover": 17.4,
    },
    "contains_che": {
        "label": "Token contém <che>",
        "alpha": 0.90501,
        "p1": 0.16838,
        "p2": 0.03489,
        "crossover": 25.7,
    },
    "contains_she": {
        "label": "Token contém <she>",
        "alpha": 0.74403,
        "p1": 0.12395,
        "p2": 0.02811,
        "crossover": 24.6,
    },
    "ends_aiin": {
        "label": "Token termina com <aiin>",
        "alpha": 0.93027,
        "p1": 0.12892,
        "p2": 0.02001,
        "crossover": 37.8,
    },
}

CORPUS_LABELS: dict[str, str] = {
    "eva": "EVA histórica",
    "vulgate": "Vulgata",
    "luther": "Lutero",
    "alice": "Alice",
    "chinese": "Chinês (pinyin)",
    "idra_rabba": "Idra Rabba (aramaico)",
    "v101": "v101 nativa",
    "v101_native": "v101 nativa",
    "v101_eva": "v101 (STA → EVA)",
}

# Paleta Okabe-Ito amigável a daltonismo.
CORPUS_COLORS: dict[str, str] = {
    "eva": "#D55E00",
    "vulgate": "#0072B2",
    "luther": "#009E73",
    "alice": "#CC79A7",
    "chinese": "#E69F00",
    "idra_rabba": "#882255",
    "v101": "#222222",
    "v101_native": "#222222",
    "v101_eva": "#56B4E9",
}

SECTION_LABELS: dict[str, str] = {
    "all": "EVA inteira (1r–116v)",
    "herbal": "Herbal (1r–66v)",
    "astrological": "Astrológica (67r–73v)",
    "biological": "Biológica (75r–84v)",
    "pharmaceutical": "Farmacêutica (87r–102v)",
    "recipes": "Receitas (103r–116v)",
}

MODE_LABELS: dict[str, str] = {
    "uniform": "Embaralhamento uniforme por caracteres (latino: 30 cód.; aramaico/v101 nativa: 32)",
    "frequency_rank": "Embaralhamento por ranking de frequência (32 códigos)",
    "stratified_hamming": "Embaralhamento estratificado (frequência + peso de Hamming)",
}
