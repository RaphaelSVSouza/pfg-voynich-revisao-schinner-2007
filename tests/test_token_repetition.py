"""Testes unitários e de integração das Partes 2 e 3 de Schinner (2007)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import pytest

import pfg


def _brute_force_similar_gaps(tokens: list[str], max_dissimilarity: float = 30.0) -> np.ndarray:
    """Referência exata O(N^2) para validar o grafo de similaridade e a varredura reversa."""
    gaps: list[int] = []
    for i, tok_i in enumerate(tokens):
        for j in range(i + 1, len(tokens)):
            if pfg.token_dissimilarity(tok_i, tokens[j]) <= max_dissimilarity:
                gaps.append(j - i - 1)
                break
    return np.asarray(gaps, dtype=np.int32)


def test_levenshtein_and_dissimilarity_strings_and_atomic_symbols() -> None:
    assert pfg.levenshtein_distance("daiin", "daiin") == 0
    assert pfg.levenshtein_distance("daiin", "daiim") == 1
    assert pfg.levenshtein_distance("daiin", "aiin") == 1
    assert pfg.levenshtein_distance("kitten", "sitting") == 3
    assert pfg.levenshtein_distance("kitten", "sitting", max_distance=2) == 3
    assert pfg.levenshtein_distance("kitten", "sitting", max_distance=3) == 3
    assert pfg.token_dissimilarity("daiin", "daiim") == pytest.approx(20.0)
    assert pfg.token_dissimilarity("", "") == 0.0

    # Suporte a tuplas de símbolos atômicos (v101 nativa).
    a = ("@193;", "a", "b", "c", "d")
    b = ("@193;", "a", "x", "c", "d")
    assert pfg.levenshtein_distance(a, b) == 1
    assert pfg.token_dissimilarity(a, b) == pytest.approx(20.0)


def test_similar_token_gaps_matches_bruteforce_across_lengths() -> None:
    # Mistura tokens curtos (k_max=0), médios (k_max=1) e longos (k_max>=2).
    tokens = [
        "a", "ab", "abc",
        "daiin", "daiim", "chedy", "shedy",
        "qokeedy", "qokeedi", "qokedy", "qokxxxy",
        "abcdefghij", "abcdefgxyj", "abcdefghik", "zzzzzzzzzz",
        "daiin", "qokeedy", "ab", "shedy", "abcdefghij",
    ]
    fast = pfg.similar_token_gaps(tokens, max_dissimilarity=30.0)
    ref = _brute_force_similar_gaps(tokens, max_dissimilarity=30.0)
    np.testing.assert_array_equal(fast, ref)


def test_similar_token_repetition_uses_v101_atomic_symbols() -> None:
    v101_synth = pfg.PreparedCorpus(
        tokens=["@193;abcd", "@193;abce", "zzzzz", "@193;abcd"],
        locations=["<f1r.1>"] * 4,
        report={"character_count": 20},
        symbol_tokens=[
            ["@193;", "a", "b", "c", "d"],
            ["@193;", "a", "b", "c", "e"],
            ["z", "z", "z", "z", "z"],
            ["@193;", "a", "b", "c", "d"],
        ],
    )
    res = pfg.analyze_similar_token_repetition(
        v101_synth, max_dissimilarity=30.0, max_gap=5, fit=False, scrambled=True, seed=42
    )
    # Com símbolos atômicos, "@193;abcd" e "@193;abce" têm comprimento 5 e d=1 (20% <= 30%),
    # portanto os gaps são [0 (0->1), 1 (1->3)].
    assert res["total_gaps"] == 2
    assert res["counts"][0] == 1
    assert res["counts"][1] == 1
    assert res["scrambled"] is not None


def test_eq12_and_eq13_fits_recover_synthetic_parameters() -> None:
    ns = np.arange(101, dtype=np.float64)

    y12 = pfg.eq12_model(ns, 3.5, 0.15, 0.988)
    fit12 = pfg.fit_similar_distribution(ns, y12)
    assert fit12["a"] == pytest.approx(3.5, rel=1e-3)
    assert fit12["b"] == pytest.approx(0.15, rel=1e-3)
    assert fit12["q"] == pytest.approx(0.988, rel=1e-4)
    assert fit12["r2"] > 0.99999

    y13 = pfg.eq13_model(ns, 0.50275, 0.28531, 0.10482)
    fit13 = pfg.fit_geometric_mixture(ns, y13)
    assert fit13["alpha"] == pytest.approx(0.50275, rel=1e-3)
    assert fit13["p1"] == pytest.approx(0.28531, rel=1e-3)
    assert fit13["p2"] == pytest.approx(0.10482, rel=1e-3)
    assert fit13["crossover"] == pytest.approx(4.5, abs=0.1)
    assert fit13["r2"] > 0.99999


@pytest.mark.dados
def test_selected_token_gaps_and_table3_conditions_on_real_eva() -> None:
    eva = pfg.load_corpus("eva", recipe="calibrated")
    res = pfg.analyze_eva_table3_conditions(eva, max_gap=100, include_scrambled=True, seed=2007)
    df = pfg.validate_table3_selected(res)

    assert len(df) == 5
    assert list(df["condicao"]) == list(pfg.TABLE3_SELECTED)

    # Confere aproximação muito estreita à Tabela 3 de Schinner (2007) em todas as 5 linhas.
    for cond_name, ref in pfg.TABLE3_SELECTED.items():
        fit = res[cond_name]["fit"]
        assert fit is not None
        assert abs(fit["alpha"] - ref["alpha"]) < 0.02
        assert abs(fit["p1"] - ref["p1"]) < 0.01
        assert abs(fit["p2"] - ref["p2"]) < 0.005
        assert abs(fit["crossover"] - ref["crossover"]) < 1.5
        assert fit["r2"] > 0.97
        assert fit["r2"] >= fit["single_r2"]


def test_part2_and_part3_validation_and_plots_return_figures(tmp_path: Path) -> None:
    eva_synth = pfg.PreparedCorpus(
        tokens=["qokedy", "qokaiin", "chedy", "shedy", "daiin", "cthey", "qokal"] * 80,
        locations=["<f1r.1>"] * 560,
        report={"character_count": 3200},
    )
    vulgate_synth = pfg.PreparedCorpus(
        tokens=["in", "principio", "creavit", "deus", "caelum", "et", "terram"] * 80,
        locations=["line:1"] * 560,
        report={"character_count": 3000},
    )
    luther_synth = pfg.PreparedCorpus(
        tokens=["am", "anfang", "schuf", "gott", "himmel", "und", "erde"] * 80,
        locations=["line:1"] * 560,
        report={"character_count": 2800},
    )

    sim = pfg.analyze_corpora_similar_repetition(
        {"eva": eva_synth, "vulgate": vulgate_synth},
        max_dissimilarity=30.0,
        max_gap=40,
        fit_corpora=("eva",),
        scrambled_corpora=("eva", "vulgate"),
        seed=2007,
    )
    df_f3 = pfg.validate_figure3_similar_fit(sim)
    assert list(df_f3["corpus"]) == ["eva", "vulgate"]

    t3 = pfg.analyze_eva_table3_conditions(eva_synth, max_gap=40, include_scrambled=True, seed=2007)
    luther_und = pfg.analyze_selected_token_repetition(
        luther_synth, lambda t: t == "und", condition_name="luther_und", max_gap=40, fit=False
    )

    figs = [
        pfg.plots.plot_similar_token_repetition(sim, max_gap=40, save_path=tmp_path / "fig3.png"),
        pfg.plots.plot_similar_token_scrambled(sim, max_gap=30, save_path=tmp_path / "fig4.png"),
        pfg.plots.plot_selected_token_repetition(
            t3["begins_q"], luther_und, max_gap=30, save_path=tmp_path / "fig5.png"
        ),
        pfg.plots.plot_table3_conditions(t3, max_gap=30, save_path=tmp_path / "t3.png"),
    ]
    for fig in figs:
        assert isinstance(fig, Figure)
        plt.close(fig)

    for png in ("fig3.png", "fig4.png", "fig5.png", "t3.png"):
        assert (tmp_path / png).stat().st_size > 0
