"""Autocorrelação de bits C(l) e média cumulativa Cc(l), Eqs. (4)–(5) de Schinner (2007)."""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from numbers import Integral

import numpy as np
from scipy.signal import correlate

from pfg.encoding import (
    VALID_SAMPLE_MODES,
    encode_corpus,
    index_symbols,
    sample_code_table,
    uniform_alphabet_and_pool,
)
from pfg.preprocessing import PreparedCorpus


def _positive_integer(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool) and int(value) > 0


def cumulative_autocorrelation(values) -> np.ndarray:
    """Eq. (5): Cc(l) = (1/l) * sum_{k=1}^l C(k), sem incluir C(0)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or not len(arr) or not np.all(np.isfinite(arr)):
        raise ValueError("Forneça valores finitos de C(1) até C(l), sem omitir lags")
    return np.cumsum(arr) / np.arange(1, len(arr) + 1)


def autocorrelation_curve(
    bits: str,
    *,
    max_lag: int | None = None,
    mean_policy: str = "valid_starts",
) -> list[dict]:
    """Eq. (4) bruta, sem circularidade e sem divisão por C(0).

    - ``valid_starts``: usa a média dos bits nos inícios válidos de cada lag.
    - ``global``: usa a média global da sequência inteira.
    """
    if not isinstance(bits, str) or not bits or set(bits) - {"0", "1"}:
        raise ValueError("Use uma sequência binária não vazia contendo apenas '0' e '1'")
    if mean_policy not in {"valid_starts", "global"}:
        raise ValueError("mean_policy deve ser 'valid_starts' ou 'global'")

    size = len(bits)
    maximum = min(30_000, (size + 1) // 10) if max_lag is None else max_lag
    if max_lag is None and maximum == 0:
        raise ValueError("Sequência curta demais; forneça max_lag explícito")
    if not _positive_integer(maximum) or int(maximum) >= size:
        raise ValueError("max_lag deve ser um inteiro entre 1 e len(bits) - 1")

    max_step = int(maximum)
    values = np.frombuffer(bits.encode("ascii"), dtype=np.uint8).astype(np.float64) - 48
    lags = np.arange(max_step + 1)
    pair_counts = size - lags

    # Correlação linear (zero padding); arredonda apenas resíduos numéricos da FFT.
    product_sums = np.rint(
        correlate(values, values, mode="full", method="fft")[size - 1 : size + max_step]
    )
    prefix = np.concatenate(([0.0], np.cumsum(values)))
    means_start = prefix[pair_counts] / pair_counts
    means_used = (
        means_start
        if mean_policy == "valid_starts"
        else np.full(max_step + 1, values.mean())
    )
    joint_means = product_sums / pair_counts
    correlations = joint_means - means_used**2
    cumulative = cumulative_autocorrelation(correlations[1:])

    return [
        {
            "lag": int(lag),
            "sample_count": int(pair_counts[lag]),
            "mean_start": float(means_start[lag]),
            "mean_used": float(means_used[lag]),
            "joint_mean": float(joint_means[lag]),
            "autocorrelation": float(correlations[lag]),
            "cumulative_autocorrelation": (
                None if lag == 0 else float(cumulative[lag - 1])
            ),
        }
        for lag in lags
    ]


def adjacent_average(values, *, window: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Média móvel centrada apenas para suavização visual (ex.: 100 pontos na Figura 2)."""
    if not _positive_integer(window):
        raise ValueError("window deve ser um inteiro positivo")
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or not len(arr) or not np.all(np.isfinite(arr)):
        raise ValueError("Valores da média adjacente devem ser finitos e não vazios")
    win = int(window)
    if len(arr) < win:
        return np.array([]), np.array([])
    sums = np.concatenate(([0.0], np.cumsum(arr)))
    averaged = (sums[win:] - sums[:-win]) / win
    centers = np.arange(1, len(averaged) + 1) + (win - 1) / 2
    return centers, averaged


def analyze_autocorrelation(
    source: str | PreparedCorpus,
    *,
    strategy: str = "fixed",
    mapping: Mapping[str, str] | None = None,
    include_spaces: bool = False,
    allow_shared_tail: bool = False,
    max_lag: int | None = None,
    mean_policy: str = "valid_starts",
) -> dict:
    """Calcula C(l) e Cc(l) a partir de bits ou diretamente de um PreparedCorpus."""
    encoding_meta = None
    if isinstance(source, PreparedCorpus):
        encoded = encode_corpus(
            source,
            strategy=strategy,
            mapping=mapping,
            include_spaces=include_spaces,
            allow_shared_tail=allow_shared_tail,
        )
        bits = encoded["bits"]
        encoding_meta = encoded["encoding"]
    else:
        bits = source

    curve = autocorrelation_curve(bits, max_lag=max_lag, mean_policy=mean_policy)
    return {
        "method": "schinner_2007_bit_autocorrelation",
        "bit_count": len(bits),
        "one_fraction": bits.count("1") / len(bits),
        "encoding": encoding_meta,
        "parameters": {
            "max_lag": curve[-1]["lag"],
            "max_lag_requested": max_lag,
            "default_limit": "min(30000, floor((bit_count+1)/10))",
            "mean_policy": mean_policy,
            "lag_grid": "all_integers",
            "normalized": False,
            "cumulative_includes_lag_zero": False,
            "boundary": "all_non_wrapping_pairs",
            "backend": "linear_fft_rounded_binary_product_sums",
        },
        "curve": curve,
    }


def analyze_corpora_autocorrelation(
    corpora: Mapping[str, PreparedCorpus],
    *,
    strategy: str = "fixed",
    mapping: Mapping[str, str] | None = None,
    include_spaces: bool = False,
    allow_shared_tail: bool = False,
    max_lag: int | None = None,
    mean_policy: str = "valid_starts",
) -> dict[str, dict]:
    """Executa a análise de autocorrelação para um dicionário de corpora."""
    return {
        name: analyze_autocorrelation(
            corpus,
            strategy=strategy,
            mapping=mapping,
            include_spaces=include_spaces,
            allow_shared_tail=allow_shared_tail,
            max_lag=max_lag,
            mean_policy=mean_policy,
        )
        for name, corpus in corpora.items()
    }


def _cumulative_cc_from_bit_values(
    values: np.ndarray,
    *,
    max_lag: int,
    mean_policy: str = "valid_starts",
) -> np.ndarray:
    """Versão vetorizada de Cc(1..max_lag) a partir de vetor float64 de bits 0/1."""
    size = int(values.size)
    lags = np.arange(max_lag + 1)
    pair_counts = size - lags
    product_sums = np.rint(
        correlate(values, values, mode="full", method="fft")[size - 1 : size + max_lag]
    )
    if mean_policy == "valid_starts":
        prefix = np.concatenate(([0.0], np.cumsum(values)))
        means_used = prefix[pair_counts] / pair_counts
    else:
        means_used = np.full(max_lag + 1, float(values.mean()))
    correlations = (product_sums / pair_counts) - means_used**2
    return cumulative_autocorrelation(correlations[1:])


def evaluate_autocorrelation_ensemble(
    corpora: Mapping[str, PreparedCorpus],
    *,
    mode: str = "uniform",
    num_tables: int = 100,
    base_seed: int = 2007,
    max_lag: int = 30_000,
    smooth_window: int = 100,
    mean_policy: str = "valid_starts",
    workers: int = 1,
) -> dict[str, dict]:
    """Avalia a dispersão de Cc(l) suavizada (Figura 2) sob múltiplas tabelas de 5 bits."""
    if not corpora:
        raise ValueError("Forneça ao menos um corpus para avaliar o ensemble de autocorrelação")
    if mode not in VALID_SAMPLE_MODES:
        raise ValueError(f"Modo inválido: {mode!r}")
    if not _positive_integer(num_tables) or int(num_tables) < 2:
        raise ValueError("num_tables deve ser um inteiro de pelo menos 2")
    if mean_policy not in {"valid_starts", "global"}:
        raise ValueError("mean_policy deve ser 'valid_starts' ou 'global'")
    if not _positive_integer(workers):
        raise ValueError("workers deve ser um inteiro positivo")

    seeds = [int(base_seed) + i for i in range(int(num_tables))]
    results: dict[str, dict] = {}

    for cid, corpus in corpora.items():
        symbols = corpus.symbols
        bit_count = 5 * len(symbols)
        eff_max_lag = min(int(max_lag), bit_count - 1)
        eff_window = min(int(smooth_window), eff_max_lag)
        alphabet, symbol_ids = index_symbols(symbols)
        if mode == "uniform":
            shared, pool = uniform_alphabet_and_pool(
                symbols, has_atomic_tokens=corpus.symbol_tokens is not None
            )
        else:
            shared, pool = None, None

        def _one_seed(seed: int) -> tuple[np.ndarray, float, float]:
            tbl = sample_code_table(
                symbols,
                mode=mode,
                seed=seed,
                shared_alphabet=shared,
                code_pool=pool,
            )
            bit_table = np.asarray(
                [[1.0 if b == "1" else 0.0 for b in tbl["mapping"][sym]] for sym in alphabet],
                dtype=np.float64,
            )
            bit_vals = bit_table[symbol_ids].reshape(-1)
            cc = _cumulative_cc_from_bit_values(
                bit_vals, max_lag=eff_max_lag, mean_policy=mean_policy
            )
            centers, smoothed = adjacent_average(cc, window=eff_window)
            if not len(smoothed):
                centers = np.arange(1, len(cc) + 1, dtype=np.float64)
                smoothed = cc
            peak_idx = int(np.argmax(smoothed))
            return smoothed, float(smoothed[peak_idx]), float(centers[peak_idx])

        if int(workers) > 1:
            with ThreadPoolExecutor(max_workers=int(workers)) as ex:
                trial_out = list(ex.map(_one_seed, seeds))
        else:
            trial_out = [_one_seed(s) for s in seeds]

        mat = np.vstack([t[0] for t in trial_out])
        peaks = np.asarray([t[1] for t in trial_out], dtype=np.float64)
        peak_lags = np.asarray([t[2] for t in trial_out], dtype=np.float64)
        centers = (
            np.arange(1, mat.shape[1] + 1, dtype=np.float64) + (eff_window - 1) / 2.0
            if eff_max_lag >= eff_window
            else np.arange(1, mat.shape[1] + 1, dtype=np.float64)
        )
        qs = np.quantile(mat, [0.025, 0.25, 0.50, 0.75, 0.975], axis=0)
        results[cid] = {
            "corpus_id": cid,
            "mode": mode,
            "num_tables": int(num_tables),
            "base_seed": int(base_seed),
            "max_lag": eff_max_lag,
            "smooth_window": eff_window,
            "mean_policy": mean_policy,
            "x": centers,
            "Cc_p025": qs[0],
            "Cc_p25": qs[1],
            "Cc_median": qs[2],
            "Cc_p75": qs[3],
            "Cc_p975": qs[4],
            "peak_cc_median": float(np.median(peaks)),
            "peak_cc_p025": float(np.quantile(peaks, 0.025)),
            "peak_cc_p975": float(np.quantile(peaks, 0.975)),
            "peak_lag_median": float(np.median(peak_lags)),
            "fraction_positive_peak": float(np.mean(peaks > 0.0)),
        }

    return results
