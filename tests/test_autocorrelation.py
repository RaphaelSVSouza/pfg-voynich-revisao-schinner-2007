"""Testes de autocorrelação C(l) e média cumulativa Cc(l), Eqs. (4)–(5)."""

from __future__ import annotations

from itertools import product

import pytest

from pfg.autocorrelation import (
    adjacent_average,
    analyze_autocorrelation,
    analyze_corpora_autocorrelation,
    autocorrelation_curve,
    cumulative_autocorrelation,
)
from pfg.preprocessing import PreparedCorpus


def test_fft_autocorrelation_matches_direct_pair_enumeration() -> None:
    for values in product((0, 1), repeat=5):
        bits = "".join(map(str, values))
        for policy in ("valid_starts", "global"):
            curve = autocorrelation_curve(bits, max_lag=4, mean_policy=policy)
            assert curve[0]["cumulative_autocorrelation"] is None
            for lag, point in enumerate(curve):
                first = values[: 5 - lag]
                second = values[lag:]
                joint = sum(a * b for a, b in zip(first, second)) / len(first)
                mean = sum(first) / len(first) if policy == "valid_starts" else sum(values) / 5
                assert point["autocorrelation"] == pytest.approx(joint - mean * mean)


def test_cumulative_autocorrelation_and_adjacent_average() -> None:
    assert cumulative_autocorrelation([-1 / 9, -1, -1]).tolist() == pytest.approx(
        [-1 / 9, -5 / 9, -19 / 27]
    )
    lags, avg = adjacent_average([1, 2, 3, 4], window=3)
    assert lags.tolist() == [2.0, 3.0]
    assert avg.tolist() == [2.0, 3.0]
    assert len(adjacent_average([1, 2], window=5)[0]) == 0


def test_analyze_autocorrelation_accepts_prepared_corpora() -> None:
    c1 = PreparedCorpus(["ab", "cd"] * 10, ["line:1"] * 20, {})
    c2 = PreparedCorpus(["ef", "gh"] * 10, ["line:1"] * 20, {})
    batch = analyze_corpora_autocorrelation({"eva": c1, "vulgate": c2}, max_lag=15)
    assert set(batch) == {"eva", "vulgate"}
    assert batch["eva"]["parameters"]["max_lag"] == 15
    assert analyze_autocorrelation("1000", max_lag=3)["curve"][1]["autocorrelation"] == pytest.approx(-1 / 9)
