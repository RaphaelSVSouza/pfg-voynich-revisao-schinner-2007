"""Caminhada aleatória, flutuação F(l) e ensemble Monte Carlo de tabelas de 5 bits."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from numbers import Integral
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from pfg.encoding import (
    FIVE_BIT_CODES,
    SCHINNER_ALPHABET,
    VALID_SAMPLE_MODES,
    encode_corpus,
    index_symbols,
    mapping_to_step_table,
    sample_code_table,
    uniform_alphabet_and_pool,
)
from pfg.preprocessing import PreparedCorpus, slice_eva_section
from pfg.references import TABLE2_SECTIONS


def _positive_integer(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool) and int(value) > 0


def random_walk(bits: str) -> np.ndarray:
    """Eq. (1): mapeia 0 -> -1 e 1 -> +1; B bits geram B+1 posições com y[0]=0."""
    if not isinstance(bits, str) or not bits or set(bits) - {"0", "1"}:
        raise ValueError("Use uma sequência binária não vazia contendo apenas '0' e '1'")
    values = np.frombuffer(bits.encode("ascii"), dtype=np.uint8).astype(np.int64) - 48
    steps = 2 * values - 1
    walk = np.empty(len(steps) + 1, dtype=np.int64)
    walk[0] = 0
    np.cumsum(steps, dtype=np.int64, out=walk[1:])
    return walk


def _walk_from_steps(steps: np.ndarray) -> np.ndarray:
    walk = np.empty(len(steps) + 1, dtype=np.int64)
    walk[0] = 0
    np.cumsum(steps, dtype=np.int64, out=walk[1:])
    return walk


def fluctuation_curve(bits: str, lags: Iterable[int]) -> list[dict]:
    """Eq. (2): F(l) = sqrt(Var[Δy]) sobre todas as B-l+1 janelas sem circularidade."""
    walk = random_walk(bits)
    scales = list(lags)
    if not scales or any(not _positive_integer(lag) or int(lag) > len(bits) for lag in scales):
        raise ValueError("Cada escala deve ser um inteiro entre 1 e a quantidade de bits")
    curve: list[dict] = []
    for lag in sorted({int(s) for s in scales}):
        displacement = walk[lag:] - walk[:-lag]
        variance = float(np.var(displacement, ddof=0))
        curve.append(
            {
                "lag": lag,
                "sample_count": len(displacement),
                "mean_displacement": float(np.mean(displacement)),
                "variance": variance,
                "fluctuation": float(np.sqrt(variance)),
            }
        )
    return curve


def _fluctuation_values_from_steps(steps: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """Versão vetorizada com buffer reutilizável e dot BLAS, equivalente a fluctuation_curve."""
    walk = _walk_from_steps(steps).astype(np.float64, copy=False)
    n_walk = len(walk)
    buf = np.empty(n_walk, dtype=np.float64)
    fluctuations = np.empty(len(lags), dtype=np.float64)
    for idx, lag in enumerate(lags):
        step_lag = int(lag)
        m = n_walk - step_lag
        np.subtract(walk[step_lag:], walk[:-step_lag], out=buf[:m])
        view = buf[:m]
        view -= float(view.mean())
        fluctuations[idx] = math.sqrt(max(float(np.dot(view, view)) / m, 0.0))
    return fluctuations


def _dfa1_values_from_steps(steps: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """DFA de 1ª ordem (remoção de tendência linear por segmento, ida e volta)."""
    centered = steps.astype(np.float64, copy=False) - float(np.mean(steps))
    profile = np.cumsum(centered, dtype=np.float64)
    n = profile.size
    out = np.full(len(lags), np.nan, dtype=np.float64)
    for idx, scale in enumerate(lags):
        s_int = int(scale)
        n_seg = n // s_int
        if s_int < 4 or n_seg < 2:
            continue
        fwd = profile[: n_seg * s_int].reshape(n_seg, s_int)
        bwd = profile[n - n_seg * s_int :].reshape(n_seg, s_int)
        segs = np.vstack((fwd, bwd))
        x = np.arange(s_int, dtype=np.float64)
        xm = x - float(x.mean())
        denom = float(np.dot(xm, xm))
        ym = segs - segs.mean(axis=1, keepdims=True)
        slope = (ym @ xm) / denom
        resid = ym - slope[:, None] * xm[None, :]
        out[idx] = math.sqrt(max(float(np.mean(resid * resid)), 0.0))
    return out


def dfa1_fluctuation_curve(bits: str, lags: Iterable[int]) -> list[dict]:
    """Curva de flutuação DFA-1 (remoção de tendência linear local) para uma sequência binária."""
    if not isinstance(bits, str) or not bits or set(bits) - {"0", "1"}:
        raise ValueError("Use uma sequência binária não vazia contendo apenas '0' e '1'")
    scales = sorted({int(s) for s in lags})
    if not scales or any(not _positive_integer(lag) or lag > len(bits) for lag in scales):
        raise ValueError("Cada escala deve ser um inteiro entre 1 e a quantidade de bits")
    values = np.frombuffer(bits.encode("ascii"), dtype=np.uint8).astype(np.int64) - 48
    steps = 2 * values - 1
    lag_arr = np.asarray(scales, dtype=np.int64)
    dfa_vals = _dfa1_values_from_steps(steps, lag_arr)
    return [
        {
            "lag": int(lag),
            "segment_count": 2 * (len(bits) // int(lag)) if int(lag) >= 4 else 0,
            "fluctuation": float(val) if np.isfinite(val) else float("nan"),
        }
        for lag, val in zip(scales, dfa_vals)
        if np.isfinite(val)
    ]


def logarithmic_lags(
    bit_count: int,
    *,
    max_lag: int | None = None,
    num_lags: int = 100,
) -> list[int]:
    """Grade logarítmica única de escalas; limite padrão floor(N/10), com N = bit_count + 1."""
    if not _positive_integer(bit_count):
        raise ValueError("A quantidade de bits deve ser um inteiro positivo")
    if not _positive_integer(num_lags) or int(num_lags) < 2:
        raise ValueError("num_lags deve ser um inteiro de pelo menos 2")
    maximum = (int(bit_count) + 1) // 10 if max_lag is None else max_lag
    if max_lag is None and maximum == 0:
        raise ValueError("Sequência curta demais para N/10; forneça max_lag explícito")
    if not _positive_integer(maximum) or int(maximum) > int(bit_count):
        raise ValueError("max_lag deve estar entre 1 e a quantidade de bits")
    return np.unique(np.rint(np.geomspace(1, int(maximum), int(num_lags))).astype(np.int64)).tolist()


def compute_crossover(amplitude: float, exponent: float) -> float | None:
    """Ponto algébrico l_co onde a*l^alpha cruza sqrt(l); None se degenerado/extremo."""
    if amplitude <= 0 or abs(exponent - 0.5) <= 0.001:
        return None
    log_lco = -math.log(amplitude) / (exponent - 0.5)
    # Limita |log(l_co)| < 25 (~7,2e10) para evitar overflow numérico em float64.
    if abs(log_lco) >= 25.0:
        return None
    return float(math.exp(log_lco))


def fit_power_law(curve: list[dict], *, min_lag: int, max_lag: int) -> dict:
    """Ajusta F(l) = a * l^alpha por mínimos quadrados ordinários em escala log-log."""
    if not _positive_integer(min_lag) or not _positive_integer(max_lag) or int(min_lag) > int(max_lag):
        raise ValueError("Intervalo de ajuste inválido; use inteiros 1 <= min_lag <= max_lag")
    selected = [point for point in curve if int(min_lag) <= point["lag"] <= int(max_lag)]
    if any(not np.isfinite(point["fluctuation"]) or point["fluctuation"] < 0 for point in selected):
        raise ValueError("As flutuações do ajuste devem ser finitas e não negativas")
    positive = [point for point in selected if point["fluctuation"] > 0]
    if len({point["lag"] for point in positive}) < 2:
        raise ValueError("O ajuste exige pelo menos dois valores positivos em escalas distintas")

    x = np.log([point["lag"] for point in positive])
    y = np.log([point["fluctuation"] for point in positive])
    design = np.column_stack((x, np.ones(len(x))))
    exponent, intercept = np.linalg.lstsq(design, y, rcond=None)[0]
    residuals = y - (exponent * x + intercept)
    total = float(np.sum((y - np.mean(y)) ** 2))
    amplitude = float(np.exp(intercept))
    exponent_val = float(exponent)
    return {
        "amplitude": amplitude,
        "exponent": exponent_val,
        "crossover_vs_sqrt_l": compute_crossover(amplitude, exponent_val),
        "r_squared": float(1.0 - np.sum(residuals**2) / total) if total > 0 else None,
        "lag_min": int(min_lag),
        "lag_max": int(max_lag),
        "used_lag_min": int(min(point["lag"] for point in positive)),
        "used_lag_max": int(max(point["lag"] for point in positive)),
        "point_count": len(positive),
        "zero_points_excluded": len(selected) - len(positive),
        "objective": "ordinary_least_squares_log_log",
    }


def _fit_power_law_arrays(
    lags: np.ndarray,
    fluctuations: np.ndarray,
    *,
    min_lag: int,
    max_lag: int,
) -> dict | None:
    mask = (lags >= min_lag) & (lags <= max_lag) & np.isfinite(fluctuations) & (fluctuations > 0)
    if int(np.sum(mask)) < 2:
        return None
    used_lags = lags[mask]
    x = np.log(used_lags.astype(np.float64))
    y = np.log(fluctuations[mask])
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    dx = x - x_mean
    denom = float(dx @ dx)
    if denom <= 0.0:
        return None
    exponent = float((dx @ (y - y_mean)) / denom)
    intercept = y_mean - exponent * x_mean
    amplitude = float(math.exp(intercept))
    residuals = y - (exponent * x + intercept)
    total = float(np.sum((y - y_mean) ** 2))
    return {
        "amplitude": amplitude,
        "exponent": exponent,
        "crossover_vs_sqrt_l": compute_crossover(amplitude, exponent),
        "r_squared": float(1.0 - float(np.sum(residuals**2)) / total) if total > 0 else None,
        "lag_min": int(min_lag),
        "lag_max": int(max_lag),
        "used_lag_min": int(used_lags[0]),
        "used_lag_max": int(used_lags[-1]),
        "point_count": int(len(used_lags)),
        "objective": "ordinary_least_squares_log_log",
    }


def _fit_power_law_wls_arrays(
    lags: np.ndarray,
    fluctuations: np.ndarray,
    *,
    min_lag: int,
    max_lag: int,
) -> dict | None:
    """Regressão ponderada em log-log com pesos w_l = 1/l (~número de blocos independentes)."""
    mask = (lags >= min_lag) & (lags <= max_lag) & np.isfinite(fluctuations) & (fluctuations > 0)
    if int(np.sum(mask)) < 2:
        return None
    used_lags = lags[mask]
    x = np.log(used_lags.astype(np.float64))
    y = np.log(fluctuations[mask])
    w = 1.0 / used_lags.astype(np.float64)
    w /= float(np.sum(w))
    x_mean = float(np.sum(w * x))
    y_mean = float(np.sum(w * y))
    dx = x - x_mean
    denom = float(np.sum(w * dx * dx))
    if denom <= 0.0:
        return None
    exponent = float(np.sum(w * dx * (y - y_mean)) / denom)
    intercept = y_mean - exponent * x_mean
    amplitude = float(math.exp(intercept))
    residuals = y - (exponent * x + intercept)
    total = float(np.sum(w * (y - y_mean) ** 2))
    return {
        "amplitude": amplitude,
        "exponent": exponent,
        "crossover_vs_sqrt_l": compute_crossover(amplitude, exponent),
        "r_squared": float(1.0 - float(np.sum(w * residuals**2)) / total) if total > 0 else None,
        "lag_min": int(min_lag),
        "lag_max": int(max_lag),
        "used_lag_min": int(used_lags[0]),
        "used_lag_max": int(used_lags[-1]),
        "point_count": int(len(used_lags)),
        "objective": "weighted_least_squares_inv_lag_log_log",
    }


def fit_power_law_wls(curve: list[dict], *, min_lag: int, max_lag: int) -> dict:
    """Ajusta F(l) = a * l^alpha por mínimos quadrados ponderados (w_l ∝ 1/l) em log-log."""
    if not _positive_integer(min_lag) or not _positive_integer(max_lag) or int(min_lag) > int(max_lag):
        raise ValueError("Intervalo de ajuste inválido; use inteiros 1 <= min_lag <= max_lag")
    lags = np.asarray([p["lag"] for p in curve], dtype=np.int64)
    flucts = np.asarray([p["fluctuation"] for p in curve], dtype=np.float64)
    fit = _fit_power_law_wls_arrays(lags, flucts, min_lag=int(min_lag), max_lag=int(max_lag))
    if fit is None:
        raise ValueError("O ajuste WLS exige pelo menos dois valores positivos em escalas distintas")
    return fit


def _fit_two_regime_arrays(
    lags: np.ndarray,
    fluctuations: np.ndarray,
    *,
    one_fraction: float,
    min_lag: int = 10,
    max_lag: int,
) -> dict | None:
    """Ajusta F(l) = sqrt(4p(1-p)l + (a*l^alpha)^2) em escala logarítmica sobre [min_lag, max_lag]."""
    mask = (lags >= min_lag) & (lags <= max_lag) & np.isfinite(fluctuations) & (fluctuations > 0)
    if int(np.sum(mask)) < 4:
        return None
    lv = lags[mask].astype(np.float64)
    yv = np.log(fluctuations[mask])
    c0 = max(4.0 * float(one_fraction) * (1.0 - float(one_fraction)), 1e-12)

    def _residuals(params: np.ndarray) -> np.ndarray:
        log_a, alpha = float(params[0]), float(params[1])
        pred = 0.5 * np.log(c0 * lv + np.exp(2.0 * log_a) * np.power(lv, 2.0 * alpha))
        return pred - yv

    opt = least_squares(_residuals, x0=[-1.5, 0.7], bounds=([-15.0, 0.4], [5.0, 1.05]))
    log_a, alpha = float(opt.x[0]), float(opt.x[1])
    amplitude = float(math.exp(log_a))
    return {
        "amplitude": amplitude,
        "exponent": alpha,
        "crossover_vs_sqrt_l": compute_crossover(amplitude, alpha),
        "lag_min": int(min_lag),
        "lag_max": int(max_lag),
        "used_lag_min": int(lv[0]),
        "used_lag_max": int(lv[-1]),
        "point_count": int(lv.size),
        "converged": bool(opt.success),
        "objective": "nonlinear_two_regime_log_space",
    }


def analyze_random_walk(
    source: str | PreparedCorpus,
    *,
    strategy: str = "fixed",
    mapping: Mapping[str, str] | None = None,
    include_spaces: bool = False,
    allow_shared_tail: bool = False,
    lags: Iterable[int] | None = None,
    max_lag: int | None = None,
    num_lags: int = 100,
    fit_range: tuple[int, int] | None = None,
) -> dict:
    """Analisa F(l) a partir de uma string binária ou diretamente de um PreparedCorpus."""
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

    if not isinstance(bits, str) or not bits or set(bits) - {"0", "1"}:
        raise ValueError("Use uma sequência binária não vazia contendo apenas '0' e '1'")
    if lags is not None and max_lag is not None:
        raise ValueError("Escolha escalas explícitas (lags) ou max_lag, não ambos")

    scales = (
        logarithmic_lags(len(bits), max_lag=max_lag, num_lags=num_lags)
        if lags is None
        else lags
    )
    curve = fluctuation_curve(bits, scales)
    schinner_max = (len(bits) + 1) // 10
    fit = None
    if fit_range is not None:
        if len(fit_range) != 2:
            raise ValueError("fit_range precisa conter exatamente (min_lag, max_lag)")
        fit = fit_power_law(curve, min_lag=fit_range[0], max_lag=fit_range[1])

    return {
        "method": "schinner_2007_displacement_fluctuation",
        "bit_count": len(bits),
        "walk_length": len(bits) + 1,
        "one_fraction": bits.count("1") / len(bits),
        "encoding": encoding_meta,
        "parameters": {
            "step_mapping": {"0": -1, "1": 1},
            "origin_included": True,
            "averaging": "all_overlapping_non_wrapping_windows",
            "variance_ddof": 0,
            "lag_grid": "logarithmic" if lags is None else "explicit",
            "requested_num_lags": num_lags if lags is None else None,
            "num_lags": len(curve),
            "lag_min": curve[0]["lag"],
            "lag_max": curve[-1]["lag"],
            "schinner_max_lag": schinner_max,
            "within_schinner_limit": curve[-1]["lag"] <= schinner_max,
        },
        "curve": curve,
        "fit": fit,
    }


# ---------------------------------------------------------------------------
# Ensemble Monte Carlo de tabelas de 5 bits
# ---------------------------------------------------------------------------


def distribution_summary(values: list[float], *, bootstrap_seed: int = 2007) -> dict:
    """ Estatísticas de dispersão: quantis empíricos (95%, 90%, IQR) e IC 95%."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    if n > 1:
        scale = float(np.max(np.abs(arr - mean)))
        std = float(scale * np.std((arr - mean) / scale, ddof=1)) if scale > 0.0 else 0.0
    else:
        std = 0.0
    se_mean = std / math.sqrt(n) if n > 0 else 0.0
    rng = np.random.default_rng(bootstrap_seed)
    boot_medians = np.median(rng.choice(arr, size=(2000, n), replace=True), axis=1)
    return {
        "count": n,
        "mean": mean,
        "std": std,
        "mean_ci95_low": mean - 1.96 * se_mean,
        "mean_ci95_high": mean + 1.96 * se_mean,
        "median_ci95_low": float(np.quantile(boot_medians, 0.025)),
        "median_ci95_high": float(np.quantile(boot_medians, 0.975)),
        "min": float(np.min(arr)),
        "p025": float(np.quantile(arr, 0.025)),
        "p05": float(np.quantile(arr, 0.05)),
        "p25": float(np.quantile(arr, 0.25)),
        "median": float(np.quantile(arr, 0.50)),
        "p75": float(np.quantile(arr, 0.75)),
        "p95": float(np.quantile(arr, 0.95)),
        "p975": float(np.quantile(arr, 0.975)),
        "max": float(np.max(arr)),
    }


def _build_ensemble_outputs(
    *,
    corpus_id: str,
    mode: str,
    lag_array: np.ndarray,
    f_matrix: np.ndarray,
    f_norm_matrix: np.ndarray,
    trials_meta: list[dict],
    base_seed: int,
    requested_num_lags: int,
    bit_count: int,
    shared_alphabet: bool,
    fit_min_lags: Sequence[int],
    symbol_sequence_sha256: str,
) -> tuple[dict, dict[str, np.ndarray]]:
    lag_max = int(lag_array[-1])
    q_levels = [0.0, 0.025, 0.05, 0.25, 0.50, 0.75, 0.95, 0.975, 1.0]
    quantiles = np.quantile(f_matrix, q_levels, axis=0)
    norm_quantiles = np.quantile(f_norm_matrix, q_levels, axis=0)

    positive_mask = np.all(f_matrix > 0, axis=0)
    log_std = np.full(len(lag_array), np.nan, dtype=np.float64)
    if np.any(positive_mask):
        log_std[positive_mask] = np.std(np.log(f_matrix[:, positive_mask]), axis=0, ddof=0)

    arrays: dict[str, np.ndarray] = {
        "lags": lag_array,
        "F_trials": f_matrix,
        "F_norm_trials": f_norm_matrix,
        "F_min": quantiles[0],
        "F_p025": quantiles[1],
        "F_p05": quantiles[2],
        "F_p25": quantiles[3],
        "F_median": quantiles[4],
        "F_p75": quantiles[5],
        "F_p95": quantiles[6],
        "F_p975": quantiles[7],
        "F_max": quantiles[8],
        "F_mean": np.mean(f_matrix, axis=0),
        "F_std": np.std(f_matrix, axis=0, ddof=0),
        "F_log_std": log_std,
        "F_norm_p025": norm_quantiles[1],
        "F_norm_p05": norm_quantiles[2],
        "F_norm_p25": norm_quantiles[3],
        "F_norm_median": norm_quantiles[4],
        "F_norm_p75": norm_quantiles[5],
        "F_norm_p95": norm_quantiles[6],
        "F_norm_p975": norm_quantiles[7],
    }

    alpha_summary: dict[str, dict] = {}
    for min_lag in fit_min_lags:
        key = str(min_lag)
        exponents = [t["fits"][key]["exponent"] for t in trials_meta if key in t["fits"]]
        if exponents:
            median_fit = _fit_power_law_arrays(
                lag_array, arrays["F_median"], min_lag=int(min_lag), max_lag=lag_max
            )
            stats = distribution_summary(
                exponents, bootstrap_seed=int(base_seed) + int(min_lag)
            )
            alpha_summary[key] = {
                "lag_min": int(min_lag),
                "lag_max": lag_max,
                **stats,
                "median_curve_exponent": median_fit["exponent"] if median_fit else None,
                "median_curve_amplitude": median_fit["amplitude"] if median_fit else None,
            }

    one_fractions = np.asarray([t["one_fraction"] for t in trials_meta], dtype=np.float64)
    summary = {
        "corpus_id": corpus_id,
        "mode": mode,
        "parameters": {
            "num_tables": len(trials_meta),
            "base_seed": int(base_seed),
            "seeds": [int(t["seed"]) for t in trials_meta],
            "requested_num_lags": int(requested_num_lags),
            "num_lags": len(lag_array),
            "lag_min": int(lag_array[0]),
            "lag_max": lag_max,
            "bit_count": int(bit_count),
            "walk_length": int(bit_count) + 1,
            "shared_alphabet": bool(shared_alphabet),
            "fit_min_lags": [int(x) for x in fit_min_lags],
            "symbol_sequence_sha256": symbol_sequence_sha256,
        },
        "one_fraction_summary": {
            "mean": float(np.mean(one_fractions)),
            "std": float(np.std(one_fractions, ddof=0)),
            "min": float(np.min(one_fractions)),
            "median": float(np.median(one_fractions)),
            "max": float(np.max(one_fractions)),
        },
        "alpha_summary": alpha_summary,
        "trials": trials_meta,
    }
    return summary, arrays


def evaluate_table_ensemble(
    corpus: PreparedCorpus,
    *,
    mode: str = "uniform",
    num_tables: int = 300,
    base_seed: int = 2007,
    num_lags: int = 100,
    max_lag: int | None = None,
    fit_min_lags: tuple[int, ...] = (2000, 5000),
    shared_alphabet: tuple[str, ...] | list[str] | None = None,
    code_pool: list[str] | None = None,
    corpus_id: str = "sample",
    workers: int = 1,
    cache_dir: str | Path | None = None,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Calcula F(l) exato sob N tabelas sorteadas por semente de forma vetorizada."""
    if mode not in VALID_SAMPLE_MODES:
        raise ValueError(f"Modo inválido: {mode!r}")
    if not _positive_integer(num_tables) or int(num_tables) < 2:
        raise ValueError("num_tables deve ser um inteiro de pelo menos 2")
    if not isinstance(base_seed, Integral) or isinstance(base_seed, bool) or int(base_seed) < 0:
        raise ValueError("base_seed deve ser um inteiro não negativo")
    if not _positive_integer(workers):
        raise ValueError("workers deve ser um inteiro positivo")

    symbols = corpus.symbols
    bit_count = 5 * len(symbols)
    lags = logarithmic_lags(bit_count, max_lag=max_lag, num_lags=num_lags)
    lag_array = np.asarray(lags, dtype=np.int64)
    lag_max = int(lag_array[-1])

    use_shared = (
        shared_alphabet
        if (mode == "uniform" and corpus.symbol_tokens is None)
        else None
    )
    symbol_sha = sha256(
        json.dumps(symbols, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()

    cache_stem: Path | None = None
    if cache_dir is not None:
        safe_id = corpus_id.replace(":", "_").replace("/", "_")
        cache_stem = Path(cache_dir) / f"{safe_id}_{mode}_n{int(num_tables)}_s{int(base_seed)}_l{int(num_lags)}"
        json_cache = cache_stem.with_suffix(".json")
        npz_cache = cache_stem.with_suffix(".npz")
        if json_cache.exists() and npz_cache.exists():
            cached_summary = json.loads(json_cache.read_text(encoding="utf-8"))
            cp = cached_summary.get("parameters", {})
            if (
                cached_summary.get("mode") == mode
                and cp.get("symbol_sequence_sha256") == symbol_sha
                and cp.get("num_tables") == int(num_tables)
                and cp.get("base_seed") == int(base_seed)
                and cp.get("shared_alphabet") == (use_shared is not None)
                and cp.get("fit_min_lags") == [int(x) for x in fit_min_lags]
                and cp.get("lag_max") == lag_max
            ):
                with np.load(npz_cache) as loaded:
                    cached_arrays = {k: loaded[k] for k in loaded.files}
                return cached_summary, cached_arrays

    alphabet, symbol_ids = index_symbols(symbols)
    seeds = [int(base_seed) + idx for idx in range(int(num_tables))]

    def _run_one(seed: int) -> tuple[np.ndarray, np.ndarray, dict]:
        table = sample_code_table(
            symbols,
            mode=mode,
            seed=seed,
            shared_alphabet=use_shared,
            code_pool=code_pool if use_shared is not None else None,
        )
        step_table = mapping_to_step_table(alphabet, table["mapping"])
        steps = step_table[symbol_ids].reshape(-1)
        fluctuations = _fluctuation_values_from_steps(steps, lag_array)
        p = table["one_fraction"]
        iid = np.sqrt(max(4.0 * p * (1.0 - p), 1e-12) * lag_array)
        fits: dict[str, dict] = {}
        for min_lag in fit_min_lags:
            fit = _fit_power_law_arrays(
                lag_array, fluctuations, min_lag=int(min_lag), max_lag=lag_max
            )
            if fit is not None:
                fits[str(min_lag)] = fit
        meta = {
            "seed": seed,
            "one_fraction": table["one_fraction"],
            "imbalance": table["imbalance"],
            "tail_fraction": table["tail_fraction"],
            "fits": fits,
            "mapping": table["mapping"],
        }
        return fluctuations, fluctuations / iid, meta

    if int(workers) > 1:
        with ThreadPoolExecutor(max_workers=int(workers)) as executor:
            results = list(executor.map(_run_one, seeds))
    else:
        results = [_run_one(seed) for seed in seeds]

    f_matrix = np.empty((len(seeds), len(lags)), dtype=np.float64)
    f_norm_matrix = np.empty((len(seeds), len(lags)), dtype=np.float64)
    trials_meta: list[dict] = []
    for idx, (fluctuations, f_norm, meta) in enumerate(results):
        f_matrix[idx] = fluctuations
        f_norm_matrix[idx] = f_norm
        trials_meta.append(meta)

    summary, arrays = _build_ensemble_outputs(
        corpus_id=corpus_id,
        mode=mode,
        lag_array=lag_array,
        f_matrix=f_matrix,
        f_norm_matrix=f_norm_matrix,
        trials_meta=trials_meta,
        base_seed=int(base_seed),
        requested_num_lags=int(num_lags),
        bit_count=bit_count,
        shared_alphabet=use_shared is not None,
        fit_min_lags=fit_min_lags,
        symbol_sequence_sha256=symbol_sha,
    )

    if cache_stem is not None:
        cache_stem.parent.mkdir(parents=True, exist_ok=True)
        cache_stem.with_suffix(".json").write_text(
            json.dumps(summary, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
            encoding="utf-8",
        )
        np.savez_compressed(cache_stem.with_suffix(".npz"), **arrays)

    return summary, arrays


def slice_table_ensemble(
    summary: dict,
    arrays: Mapping[str, np.ndarray],
    n: int,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Extrai o subconjunto exato das primeiras n tabelas (seeds base_seed..base_seed+n-1)."""
    total = int(summary["parameters"]["num_tables"])
    if not _positive_integer(n) or int(n) < 2 or int(n) > total:
        raise ValueError(f"n deve estar entre 2 e {total}; recebido {n!r}")
    count = int(n)
    params = summary["parameters"]
    return _build_ensemble_outputs(
        corpus_id=summary["corpus_id"],
        mode=summary["mode"],
        lag_array=arrays["lags"],
        f_matrix=arrays["F_trials"][:count],
        f_norm_matrix=arrays["F_norm_trials"][:count],
        trials_meta=list(summary["trials"][:count]),
        base_seed=int(params["base_seed"]),
        requested_num_lags=int(params["requested_num_lags"]),
        bit_count=int(params["bit_count"]),
        shared_alphabet=bool(params["shared_alphabet"]),
        fit_min_lags=params["fit_min_lags"],
        symbol_sequence_sha256=params["symbol_sequence_sha256"],
    )


def slice_corpora_ensemble(
    summaries: Mapping[str, dict],
    arrays_map: Mapping[str, Mapping[str, np.ndarray]],
    n: int,
) -> tuple[dict[str, dict], dict[str, dict[str, np.ndarray]]]:
    """Fatia um ensemble multi-corpus para exatamente as primeiras n tabelas."""
    sliced_summaries: dict[str, dict] = {}
    sliced_arrays: dict[str, dict[str, np.ndarray]] = {}
    for cid in summaries:
        s_sub, a_sub = slice_table_ensemble(summaries[cid], arrays_map[cid], n)
        sliced_summaries[cid] = s_sub
        sliced_arrays[cid] = a_sub
    return sliced_summaries, sliced_arrays


def evaluate_corpora_ensemble(
    corpora: Mapping[str, PreparedCorpus],
    *,
    mode: str = "uniform",
    num_tables: int = 300,
    base_seed: int = 2007,
    num_lags: int = 100,
    fit_min_lags: tuple[int, ...] = (2000, 5000),
    workers: int = 1,
    cache_dir: str | Path | None = None,
) -> tuple[dict[str, dict], dict[str, dict[str, np.ndarray]]]:
    """Avalia múltiplos corpora sob as mesmas seeds (compartilhando tabela de 30 letras quando aplicável)."""
    summaries: dict[str, dict] = {}
    arrays_map: dict[str, dict[str, np.ndarray]] = {}
    for cid, corpus in corpora.items():
        if mode == "uniform":
            shared, pool = uniform_alphabet_and_pool(
                corpus.symbols, has_atomic_tokens=corpus.symbol_tokens is not None
            )
        else:
            shared, pool = None, None
        summary, arrays = evaluate_table_ensemble(
            corpus,
            mode=mode,
            num_tables=num_tables,
            base_seed=base_seed,
            num_lags=num_lags,
            fit_min_lags=fit_min_lags,
            shared_alphabet=shared,
            code_pool=pool,
            corpus_id=cid,
            workers=workers,
            cache_dir=cache_dir,
        )
        summaries[cid] = summary
        arrays_map[cid] = arrays
    return summaries, arrays_map


def evaluate_eva_sections_ensemble(
    eva_corpus: PreparedCorpus,
    *,
    mode: str = "uniform",
    num_tables: int = 300,
    base_seed: int = 2007,
    num_lags: int = 100,
    workers: int = 1,
    cache_dir: str | Path | None = None,
) -> tuple[dict[str, dict], dict[str, dict[str, np.ndarray]]]:
    """Avalia as 6 seções da Tabela 2 de Schinner sob as mesmas seeds."""
    pool30 = list(FIVE_BIT_CODES.values())
    shared = list(SCHINNER_ALPHABET) if mode == "uniform" else None
    section_summaries: dict[str, dict] = {}
    section_arrays: dict[str, dict[str, np.ndarray]] = {}

    for sec_name, ref in TABLE2_SECTIONS.items():
        sec_corpus = slice_eva_section(eva_corpus, sec_name)
        adaptive_min = max(2000, 3 * int(ref["crossover"]))
        fit_mins = tuple(sorted({adaptive_min, 2000, 5000}))
        summary, arrays = evaluate_table_ensemble(
            sec_corpus,
            mode=mode,
            num_tables=num_tables,
            base_seed=base_seed,
            num_lags=num_lags,
            fit_min_lags=fit_mins,
            shared_alphabet=shared,
            code_pool=pool30 if shared is not None else None,
            corpus_id=f"eva:{sec_name}",
            workers=workers,
            cache_dir=cache_dir,
        )
        summary["section"] = sec_name
        summary["adaptive_lag_min"] = adaptive_min
        summary["published_reference"] = dict(ref)
        section_summaries[sec_name] = summary
        section_arrays[sec_name] = arrays
    return section_summaries, section_arrays


def rank_seeded_tables(
    corpus_summaries: Mapping[str, dict],
    *,
    fit_min_lag: int = 2000,
    eva_target_alpha: float = TABLE2_SECTIONS["all"]["exponent"],
    control_target_alpha: float = 0.5,
) -> list[dict]:
    """Ordena as seeds pela proximidade simultânea a alpha_EVA e alpha_controles=0,5."""
    key = str(fit_min_lag)
    controls = [
        c for c in ("vulgate", "luther", "alice", "chinese", "idra_rabba") if c in corpus_summaries
    ]
    if "eva" not in corpus_summaries:
        return []
    eva_trials = {
        t["seed"]: t for t in corpus_summaries["eva"]["trials"] if key in t["fits"]
    }
    ranked: list[dict] = []
    for seed, eva_trial in eva_trials.items():
        eva_alpha = eva_trial["fits"][key]["exponent"]
        eva_err = abs(eva_alpha - eva_target_alpha)
        control_alphas: dict[str, float] = {}
        control_sq_errors: list[float] = []
        for cname in controls:
            match = next(
                (
                    t
                    for t in corpus_summaries[cname]["trials"]
                    if t["seed"] == seed and key in t["fits"]
                ),
                None,
            )
            if match is not None:
                val = match["fits"][key]["exponent"]
                control_alphas[cname] = val
                control_sq_errors.append((val - control_target_alpha) ** 2)
        control_rmse = float(np.sqrt(np.mean(control_sq_errors))) if control_sq_errors else 0.0
        joint_rmse = float(
            np.sqrt(np.mean([(eva_alpha - eva_target_alpha) ** 2, *control_sq_errors]))
        )
        ranked.append(
            {
                "seed": seed,
                "eva_alpha": eva_alpha,
                "eva_abs_error": eva_err,
                "control_alphas": control_alphas,
                "control_rmse_vs_05": control_rmse,
                "joint_rmse": joint_rmse,
                "eva_one_fraction": eva_trial["one_fraction"],
                "mapping": eva_trial["mapping"],
            }
        )
    ranked.sort(key=lambda row: row["joint_rmse"])
    return ranked
