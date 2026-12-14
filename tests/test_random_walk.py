"""Testes de caminhada aleatória, F(l), regressão OLS e ensemble de tabelas."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from pfg.encoding import encode_with_map, sample_code_table
from pfg.preprocessing import PreparedCorpus
from pfg.random_walk import (
    analyze_random_walk,
    compute_crossover,
    evaluate_table_ensemble,
    fit_power_law,
    fluctuation_curve,
    logarithmic_lags,
    random_walk,
    rank_seeded_tables,
)


def test_walk_and_fluctuation_match_independent_enumeration() -> None:
    assert random_walk("0011").tolist() == [0, -1, -2, -1, 0]
    with pytest.raises(ValueError, match="binária"):
        random_walk("012")

    for values in product((0, 1), repeat=5):
        bits = "".join(map(str, values))
        curve = fluctuation_curve(bits, [1, 2, 3, 4, 5])
        for point in curve:
            lag = point["lag"]
            displacements = [
                sum(1 if b else -1 for b in values[start : start + lag])
                for start in range(6 - lag)
            ]
            mean = sum(displacements) / len(displacements)
            variance = sum((val - mean) ** 2 for val in displacements) / len(displacements)
            assert point["variance"] == pytest.approx(variance)


def test_logarithmic_lags_power_law_fit_and_crossover_safety() -> None:
    assert logarithmic_lags(99, num_lags=4) == [1, 2, 5, 10]
    curve = [
        {"lag": 1, "fluctuation": 2.0},
        {"lag": 4, "fluctuation": 4.0},
        {"lag": 16, "fluctuation": 8.0},
        {"lag": 64, "fluctuation": 999.0},
    ]
    fit = fit_power_law(curve, min_lag=1, max_lag=16)
    assert fit["amplitude"] == pytest.approx(2.0)
    assert fit["exponent"] == pytest.approx(0.5)
    assert fit["r_squared"] == pytest.approx(1.0)
    assert fit["crossover_vs_sqrt_l"] is None

    # Crossover algébrico extremo (alpha muito próximo de 0.5) não estoura float64.
    assert compute_crossover(0.1, 0.502) is None
    assert compute_crossover(0.131, 0.846) == pytest.approx(
        float(np.exp(-np.log(0.131) / (0.846 - 0.5)))
    )


def test_analyze_random_walk_accepts_prepared_corpus() -> None:
    corpus = PreparedCorpus(["ab", "cd"] * 15, ["line:1"] * 30, {})
    res = analyze_random_walk(corpus, num_lags=10, fit_range=(2, 30))
    assert res["bit_count"] == 300
    assert res["walk_length"] == 301
    assert res["fit"] is not None


def test_evaluate_table_ensemble_exact_equivalence_and_worker_determinism() -> None:
    corpus = PreparedCorpus(["abacdaef"] * 40, ["line:1"] * 40, {"character_count": 320})
    summary_seq, arrays_seq = evaluate_table_ensemble(
        corpus,
        mode="stratified_hamming",
        num_tables=5,
        base_seed=2007,
        num_lags=16,
        fit_min_lags=(10, 20),
        corpus_id="eva",
        workers=1,
    )
    summary_par, arrays_par = evaluate_table_ensemble(
        corpus,
        mode="stratified_hamming",
        num_tables=5,
        base_seed=2007,
        num_lags=16,
        fit_min_lags=(10, 20),
        corpus_id="eva",
        workers=4,
    )
    np.testing.assert_array_equal(arrays_seq["F_trials"], arrays_par["F_trials"])
    assert summary_seq["alpha_summary"]["10"]["median"] == summary_par["alpha_summary"]["10"]["median"]

    # Verifica igualdade exata com fluctuation_curve baseada em string na primeira seed.
    t0 = sample_code_table(corpus.symbols, mode="stratified_hamming", seed=2007)
    bits0 = encode_with_map(corpus.symbols, t0["mapping"])
    ref_curve = fluctuation_curve(bits0, arrays_seq["lags"].tolist())
    np.testing.assert_allclose(
        arrays_seq["F_trials"][0],
        [p["fluctuation"] for p in ref_curve],
        rtol=0.0,
        atol=1e-13,
    )

    ranked = rank_seeded_tables({"eva": summary_seq, "vulgate": summary_par}, fit_min_lag=10)
    assert len(ranked) == 5
    assert ranked[0]["joint_rmse"] <= ranked[-1]["joint_rmse"]


def test_frequency_rank_ensemble_matches_direct_encoding() -> None:
    corpus = PreparedCorpus(['aaaaabbccd', 'bbccda'] * 25, ['line:1'] * 50, {})
    summary, arrays = evaluate_table_ensemble(
        corpus, mode='frequency_rank', num_tables=3, base_seed=42,
        num_lags=16, fit_min_lags=(10,), workers=1,
    )
    table = sample_code_table(corpus.symbols, mode='frequency_rank', seed=42)
    assert summary['trials'][0]['mapping'] == table['mapping']
    direct = fluctuation_curve(encode_with_map(corpus.symbols, table['mapping']), arrays['lags'])
    np.testing.assert_allclose(arrays['F_trials'][0], [p['fluctuation'] for p in direct], atol=1e-12)
