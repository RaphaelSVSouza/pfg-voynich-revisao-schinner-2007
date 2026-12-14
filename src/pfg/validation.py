"""Validações quantitativas diretas contra os dados publicados por Schinner (2007)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import random

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, mannwhitneyu, t as student_t, wasserstein_distance

from pfg.corpora import extract_eva_section
from pfg.encoding import (
    ARAMAIC_ALPHABET,
    FIVE_BIT_CODES,
    SCHINNER_ALPHABET,
    encode_corpus,
    index_symbols,
    mapping_to_step_table,
    sample_code_table,
    uniform_alphabet_and_pool,
)
from pfg.preprocessing import PreparedCorpus
from pfg.random_walk import (
    _dfa1_values_from_steps,
    _fit_power_law_arrays,
    _fit_power_law_wls_arrays,
    _fit_two_regime_arrays,
    _fluctuation_values_from_steps,
    distribution_summary,
    fit_power_law,
    fluctuation_curve,
    logarithmic_lags,
)
from pfg.token_repetition import (
    _extract_token_sequences,
    _gap_distribution,
    _scan_similar_gaps,
    build_similarity_neighbors,
)
from pfg.references import (
    CORPUS_LABELS,
    FIGURE3_SIMILAR_FIT,
    SCHINNER_CORPORA,
    SECTION_LABELS,
    TABLE1_LEXICAL,
    TABLE2_SECTIONS,
    TABLE3_SELECTED,
)


def check_value_against_distribution(
    value: float,
    samples: Sequence[float],
    *,
    bootstrap_seed: int = 2007,
) -> dict:
    """Avalia a posição de um valor publicado na distribuição empírica das tabelas."""
    arr = np.asarray(samples, dtype=np.float64)
    stats = distribution_summary(list(arr), bootstrap_seed=bootstrap_seed)
    percentile = float(100.0 * np.mean(arr <= value))
    return {
        "published": float(value),
        "empirical_percentile": percentile,
        "in_empirical_95": bool(stats["p025"] <= value <= stats["p975"]),
        "in_empirical_90": bool(stats["p05"] <= value <= stats["p95"]),
        "in_iqr": bool(stats["p25"] <= value <= stats["p75"]),
        "in_mean_ci95": bool(stats["mean_ci95_low"] <= value <= stats["mean_ci95_high"]),
        "in_median_ci95": bool(
            stats["median_ci95_low"] <= value <= stats["median_ci95_high"]
        ),
        "delta_from_median": float(value - stats["median"]),
        "stats": stats,
    }


def compare_ensemble_with_schinner(
    corpus_summaries: Mapping[str, dict],
    corpus_arrays: Mapping[str, Mapping[str, np.ndarray]],
    section_summaries: Mapping[str, dict] | None = None,
    section_arrays: Mapping[str, Mapping[str, np.ndarray]] | None = None,
) -> dict:
    """Compara o ensemble de tabelas com a Tabela 2 (6 seções EVA), controles e v101."""
    report: dict = {"eva_sections_table2": {}, "controls_vs_05": {}, "extensions": {}}

    if section_summaries and section_arrays:
        for sec_name, ref in TABLE2_SECTIONS.items():
            if sec_name not in section_summaries:
                continue
            summary = section_summaries[sec_name]
            arrays = section_arrays[sec_name]
            adaptive_key = str(summary["adaptive_lag_min"])
            checks_by_range: dict[str, dict] = {}
            for label, key in [("adaptive", adaptive_key), ("2000", "2000"), ("5000", "5000")]:
                fits = [t["fits"][key] for t in summary["trials"] if key in t["fits"]]
                if not fits:
                    continue
                alphas = [f["exponent"] for f in fits]
                amps = [f["amplitude"] for f in fits]
                crossovers = [
                    f["crossover_vs_sqrt_l"]
                    for f in fits
                    if f["crossover_vs_sqrt_l"] is not None
                ]
                lags = arrays["lags"]
                mask = lags >= int(key)
                asym = ref["amplitude"] * (lags[mask] ** ref["exponent"])
                in_band_95 = (arrays["F_p025"][mask] <= asym) & (
                    asym <= arrays["F_p975"][mask]
                )
                in_band_90 = (arrays["F_p05"][mask] <= asym) & (
                    asym <= arrays["F_p95"][mask]
                )
                checks_by_range[label] = {
                    "lag_min": int(key),
                    "lag_max": int(lags[-1]),
                    "alpha": check_value_against_distribution(ref["exponent"], alphas),
                    "amplitude": check_value_against_distribution(ref["amplitude"], amps),
                    "crossover": (
                        check_value_against_distribution(ref["crossover"], crossovers)
                        if crossovers
                        else None
                    ),
                    "asymptote_fraction_in_F_band_95": (
                        float(np.mean(in_band_95)) if len(in_band_95) else 0.0
                    ),
                    "asymptote_fraction_in_F_band_90": (
                        float(np.mean(in_band_90)) if len(in_band_90) else 0.0
                    ),
                }
            report["eva_sections_table2"][sec_name] = {
                "label": SECTION_LABELS.get(sec_name, sec_name),
                "walk_length_ours": summary["parameters"]["walk_length"],
                "walk_length_published": ref["walk_length"],
                "published": dict(ref),
                "ranges": checks_by_range,
            }

    for cname in ("vulgate", "luther", "alice", "chinese", "idra_rabba"):
        if cname not in corpus_summaries:
            continue
        summary = corpus_summaries[cname]
        ranges: dict[str, dict] = {}
        for key in ("2000", "5000"):
            alphas = [t["fits"][key]["exponent"] for t in summary["trials"] if key in t["fits"]]
            if alphas:
                ranges[key] = check_value_against_distribution(0.5, alphas)
        report["controls_vs_05"][cname] = {
            "label": CORPUS_LABELS.get(cname, cname),
            "published_qualitative_reference": 0.5,
            "ranges": ranges,
        }

    for ext_name in ("v101_native", "v101_eva", "v101"):
        if ext_name not in corpus_summaries:
            continue
        ext_sum = corpus_summaries[ext_name]
        ext_ranges: dict[str, dict] = {}
        for key in ("2000", "5000"):
            alphas = [t["fits"][key]["exponent"] for t in ext_sum["trials"] if key in t["fits"]]
            if alphas:
                ext_ranges[key] = check_value_against_distribution(
                    TABLE2_SECTIONS["all"]["exponent"], alphas
                )
        report["extensions"][ext_name] = {
            "label": CORPUS_LABELS.get(ext_name, ext_name),
            "reference_eva_exponent": TABLE2_SECTIONS["all"]["exponent"],
            "ranges": ext_ranges,
        }

    return report


def validate_table1(
    literal_corpora: Mapping[str, PreparedCorpus],
    calibrated_corpora: Mapping[str, PreparedCorpus] | None = None,
) -> pd.DataFrame:
    """Constrói tabela comparativa das contagens lexicais contra a Tabela 1 de Schinner."""
    ordered_keys = list(SCHINNER_CORPORA)
    for extra in literal_corpora:
        if extra not in ordered_keys:
            ordered_keys.append(extra)
    if calibrated_corpora is not None:
        for extra in calibrated_corpora:
            if extra not in ordered_keys:
                ordered_keys.append(extra)

    rows: list[dict] = []
    for name in ordered_keys:
        ref = TABLE1_LEXICAL.get(name)
        lit = literal_corpora.get(name)
        cal = calibrated_corpora.get(name) if calibrated_corpora is not None else None
        row: dict = {
            "corpus": name,
            "descricao": CORPUS_LABELS.get(name, name),
            "tokens_schinner": ref["tokens"] if ref else None,
            "tipos_schinner": ref["types"] if ref else None,
        }
        if lit is not None:
            row["tokens_literal"] = lit.token_count
            row["tipos_literal"] = lit.type_count
            row["simbolos_literal"] = lit.symbol_count
            row["delta_tokens_literal"] = (
                lit.token_count - ref["tokens"] if ref else None
            )
        if cal is not None:
            row["tokens_calibrado"] = cal.token_count
            row["tipos_calibrado"] = cal.type_count
            row["simbolos_calibrado"] = cal.symbol_count
            row["walk_length_calibrado"] = cal.walk_length
            row["delta_tokens_calibrado"] = (
                cal.token_count - ref["tokens"] if ref else None
            )
        rows.append(row)
    return pd.DataFrame(rows)


def validate_eva_sections_walk_length(eva_corpus: PreparedCorpus) -> pd.DataFrame:
    """Compara o comprimento da caminhada N = 5*chars + 1 nas 6 seções da Tabela 2."""
    rows: list[dict] = []
    for sec_name, ref in TABLE2_SECTIONS.items():
        symbols = extract_eva_section(eva_corpus, sec_name)
        walk_len = 5 * len(symbols) + 1
        delta_steps = walk_len - ref["walk_length"]
        rows.append(
            {
                "secao": sec_name,
                "descricao": SECTION_LABELS[sec_name],
                "linguagem_currier": ref["currier_language"],
                "caracteres": len(symbols),
                "walk_length_obtido": walk_len,
                "walk_length_schinner": ref["walk_length"],
                "diferenca_passos": delta_steps,
                "diferenca_caracteres": delta_steps / 5.0,
            }
        )
    return pd.DataFrame(rows)


def validate_table2_sections(
    section_summaries: Mapping[str, dict],
    section_arrays: Mapping[str, Mapping[str, np.ndarray]],
    *,
    range_key: str = "adaptive",
) -> pd.DataFrame:
    """Tabela de validação das 6 seções da Tabela 2 contra a faixa empírica 95% das tabelas."""
    comp = compare_ensemble_with_schinner({}, {}, section_summaries, section_arrays)
    rows: list[dict] = []
    for sec_name, item in comp["eva_sections_table2"].items():
        if range_key not in item["ranges"]:
            continue
        check = item["ranges"][range_key]
        alpha = check["alpha"]
        amp = check["amplitude"]
        lco = check["crossover"]
        rows.append(
            {
                "secao": sec_name,
                "descricao": item["label"],
                "intervalo_bits": f"{check['lag_min']}–{check['lag_max']}",
                "alpha_schinner": alpha["published"],
                "alpha_mediana": round(alpha["stats"]["median"], 3),
                "alpha_p025": round(alpha["stats"]["p025"], 3),
                "alpha_p975": round(alpha["stats"]["p975"], 3),
                "alpha_percentil": round(alpha["empirical_percentile"], 1),
                "alpha_na_faixa_95": alpha["in_empirical_95"],
                "a_schinner": amp["published"],
                "a_mediana": round(amp["stats"]["median"], 3),
                "a_na_faixa_95": amp["in_empirical_95"],
                "lco_schinner": lco["published"] if lco else None,
                "lco_mediana": round(lco["stats"]["median"], 1) if lco else None,
                "lco_na_faixa_95": lco["in_empirical_95"] if lco else None,
                "curva_na_faixa_95_pct": round(
                    100.0 * check["asymptote_fraction_in_F_band_95"], 1
                ),
            }
        )
    return pd.DataFrame(rows)


def validate_controls_exponent(
    corpus_summaries: Mapping[str, dict],
    *,
    min_lags: Sequence[int] = (2000, 5000),
) -> pd.DataFrame:
    """Compara o expoente alpha de todos os corpora avaliados no ensemble contra as referências."""
    rows: list[dict] = []
    for cid, summary in corpus_summaries.items():
        is_voynich = cid == "eva" or cid.startswith("v101")
        ref_value = TABLE2_SECTIONS["all"]["exponent"] if is_voynich else 0.5
        ref_kind = "Tabela 2 (EVA)" if cid == "eva" else (
            "Comparação vs. EVA" if is_voynich else "Qualitativa (α ≈ 0,5)"
        )
        for min_lag in min_lags:
            key = str(min_lag)
            alphas = [
                t["fits"][key]["exponent"]
                for t in summary["trials"]
                if key in t["fits"]
            ]
            if not alphas:
                continue
            check = check_value_against_distribution(
                ref_value,
                alphas,
                bootstrap_seed=int(summary["parameters"]["base_seed"]) + int(min_lag),
            )
            stats = check["stats"]
            rows.append(
                {
                    "corpus": cid,
                    "descricao": CORPUS_LABELS.get(cid, cid),
                    "intervalo_bits": f"{min_lag}–{summary['parameters']['lag_max']}",
                    "referencia": ref_value,
                    "tipo_referencia": ref_kind,
                    "alpha_mediana": round(stats["median"], 3),
                    "alpha_p025": round(stats["p025"], 3),
                    "alpha_p975": round(stats["p975"], 3),
                    "largura_faixa_95": round(stats["p975"] - stats["p025"], 3),
                    "percentil_ref": round(check["empirical_percentile"], 1),
                    "na_faixa_95": check["in_empirical_95"],
                    "no_ic95_mediana": check["in_median_ci95"],
                }
            )
    return pd.DataFrame(rows)


def evaluate_lag_grid_sensitivity(
    corpora: Mapping[str, PreparedCorpus],
    *,
    num_lags_grid: Sequence[int] = (25, 50, 100, 300, 1000),
    strategy: str = "fixed",
    mapping: Mapping[str, str] | None = None,
    min_lags: Mapping[str, int] | None = None,
    include_linear: bool = True,
    linear_points: int = 500,
) -> pd.DataFrame:
    """Produz tabela empírica de sensibilidade de alpha à densidade e ao espaçamento dos lags.

    Compara grades logarítmicas crescentes (``num_lags_grid``) e, opcionalmente,
    uma grade linear uniforme no mesmo intervalo ``[min_lag, floor(N/10)]``,
    calculando o desvio de cada estimativa frente à grade logarítmica mais densa.
    """
    if not corpora:
        raise ValueError("Forneça ao menos um corpus para avaliar a sensibilidade da grade")
    ordered_log_grid = sorted(int(n) for n in num_lags_grid)
    max_log_n = ordered_log_grid[-1]
    rows: list[dict] = []

    for cid, corpus in corpora.items():
        bits = encode_corpus(corpus, strategy=strategy, mapping=mapping)["bits"]
        max_lag = (len(bits) + 1) // 10
        if min_lags is not None and cid in min_lags:
            min_lag = int(min_lags[cid])
        elif cid in TABLE2_SECTIONS:
            min_lag = max(2000, 3 * int(TABLE2_SECTIONS[cid]["crossover"]))
        else:
            min_lag = 2000

        corpus_rows: list[dict] = []
        ref_alpha: float | None = None

        for nl in ordered_log_grid:
            lags = [
                lag
                for lag in logarithmic_lags(len(bits), num_lags=nl)
                if min_lag <= lag <= max_lag
            ]
            curve = fluctuation_curve(bits, lags)
            fit = fit_power_law(curve, min_lag=min_lag, max_lag=max_lag)
            if nl == max_log_n:
                ref_alpha = fit["exponent"]
            corpus_rows.append(
                {
                    "corpus": cid,
                    "descricao": SECTION_LABELS.get(cid, CORPUS_LABELS.get(cid, cid)),
                    "intervalo_bits": f"{min_lag}–{max_lag}",
                    "tipo_grade": "logarítmica",
                    "num_lags_grade": nl,
                    "pontos_no_ajuste": len(lags),
                    "alpha": round(fit["exponent"], 6),
                    "amplitude": round(fit["amplitude"], 5),
                    "r_squared": round(fit["r_squared"], 6) if fit["r_squared"] is not None else None,
                    "_alpha_raw": fit["exponent"],
                }
            )

        if include_linear:
            step = max(1, (max_lag - min_lag) // int(linear_points))
            lin_lags = list(range(min_lag, max_lag + 1, step))
            curve_lin = fluctuation_curve(bits, lin_lags)
            fit_lin = fit_power_law(curve_lin, min_lag=min_lag, max_lag=max_lag)
            corpus_rows.append(
                {
                    "corpus": cid,
                    "descricao": SECTION_LABELS.get(cid, CORPUS_LABELS.get(cid, cid)),
                    "intervalo_bits": f"{min_lag}–{max_lag}",
                    "tipo_grade": "linear",
                    "num_lags_grade": len(lin_lags),
                    "pontos_no_ajuste": len(lin_lags),
                    "alpha": round(fit_lin["exponent"], 6),
                    "amplitude": round(fit_lin["amplitude"], 5),
                    "r_squared": (
                        round(fit_lin["r_squared"], 6) if fit_lin["r_squared"] is not None else None
                    ),
                    "_alpha_raw": fit_lin["exponent"],
                }
            )

        for row in corpus_rows:
            raw_alpha = row.pop("_alpha_raw")
            row[f"delta_vs_log{max_log_n}"] = (
                round(raw_alpha - ref_alpha, 6) if ref_alpha is not None else None
            )
            rows.append(row)

    return pd.DataFrame(rows)


def evaluate_ensemble_convergence(
    corpus_summaries: Mapping[str, dict],
    *,
    sample_sizes: Sequence[int] = (25, 50, 100, 200, 300, 500, 1000, 2000),
    fit_min_lag: int = 2000,
) -> pd.DataFrame:
    """Avalia a convergência de média, mediana e faixa empírica 95% conforme N cresce."""
    if not corpus_summaries:
        raise ValueError("Forneça ao menos um sumário de ensemble para avaliar convergência")
    key = str(fit_min_lag)
    rows: list[dict] = []

    for cid, summary in corpus_summaries.items():
        all_alphas = [t["fits"][key]["exponent"] for t in summary["trials"] if key in t["fits"]]
        if len(all_alphas) < 2:
            continue
        base_seed = int(summary["parameters"]["base_seed"])
        valid_ns = sorted({int(n) for n in sample_sizes if 2 <= int(n) <= len(all_alphas)})
        if len(all_alphas) not in valid_ns:
            valid_ns.append(len(all_alphas))

        ref_stats = distribution_summary(all_alphas, bootstrap_seed=base_seed + int(fit_min_lag))
        max_n = len(all_alphas)
        for n in valid_ns:
            sub = all_alphas[:n]
            stats = distribution_summary(sub, bootstrap_seed=base_seed + int(fit_min_lag))
            rows.append(
                {
                    "corpus": cid,
                    "descricao": CORPUS_LABELS.get(cid, cid),
                    "N_tabelas": n,
                    "alpha_media": round(stats["mean"], 4),
                    "alpha_mediana": round(stats["median"], 4),
                    "ic95_mediana_meia_largura": round(
                        0.5 * (stats["median_ci95_high"] - stats["median_ci95_low"]), 4
                    ),
                    "alpha_p025": round(stats["p025"], 4),
                    "alpha_p975": round(stats["p975"], 4),
                    "largura_faixa_95": round(stats["p975"] - stats["p025"], 4),
                    f"delta_mediana_vs_{max_n}": round(stats["median"] - ref_stats["median"], 4),
                    f"delta_p025_vs_{max_n}": round(stats["p025"] - ref_stats["p025"], 4),
                    f"delta_p975_vs_{max_n}": round(stats["p975"] - ref_stats["p975"], 4),
                }
            )
    return pd.DataFrame(rows)




def validate_figure3_similar_fit(similar_analyses: Mapping[str, dict]) -> pd.DataFrame:
    """Compara P_0, P_1, P_10 e o ajuste da Eq. (12) contra a Figura 3 de Schinner (2007)."""
    rows: list[dict] = []
    for cid, result in similar_analyses.items():
        probs = np.asarray(result["probabilities"], dtype=np.float64)
        fit = result.get("fit")
        scr = result.get("scrambled")
        p0_scr = (
            round(float(scr["probabilities"][0]), 4)
            if scr is not None and len(scr["probabilities"]) > 0
            else None
        )
        rows.append(
            {
                "corpus": cid,
                "descricao": CORPUS_LABELS.get(cid, cid),
                "tokens": result["token_count"],
                "tipos": result["type_count"],
                "P0": round(float(probs[0]), 4) if len(probs) > 0 else None,
                "P0_embaralhado": p0_scr,
                "P1": round(float(probs[1]), 4) if len(probs) > 1 else None,
                "P10": round(float(probs[10]), 4) if len(probs) > 10 else None,
                "a_obtido": round(fit["a"], 4) if fit else None,
                "a_schinner": FIGURE3_SIMILAR_FIT["a"] if cid == "eva" else None,
                "b_obtido": round(fit["b"], 4) if fit else None,
                "b_schinner": FIGURE3_SIMILAR_FIT["b"] if cid == "eva" else None,
                "q_obtido": round(fit["q"], 4) if fit else None,
                "q_schinner": FIGURE3_SIMILAR_FIT["q"] if cid == "eva" else None,
                "r2_eq12": round(fit["r2"], 4) if fit else None,
            }
        )
    return pd.DataFrame(rows)


def validate_table3_selected(table3_analyses: Mapping[str, dict]) -> pd.DataFrame:
    """Compara os parâmetros ajustados da Eq. (13) e x_C contra a Tabela 3 de Schinner."""
    rows: list[dict] = []
    ordered_keys = list(TABLE3_SELECTED)
    for extra in table3_analyses:
        if extra not in ordered_keys:
            ordered_keys.append(extra)

    for cond_name in ordered_keys:
        if cond_name not in table3_analyses:
            continue
        result = table3_analyses[cond_name]
        ref = TABLE3_SELECTED.get(cond_name)
        fit = result.get("fit")
        scr = result.get("scrambled")
        scr_fit = scr.get("fit") if scr else None
        rows.append(
            {
                "condicao": cond_name,
                "descricao": result.get("label", cond_name),
                "ocorrencias": result["match_count"],
                "alpha_obtido": round(fit["alpha"], 5) if fit else None,
                "alpha_schinner": ref["alpha"] if ref else None,
                "p1_obtido": round(fit["p1"], 5) if fit else None,
                "p1_schinner": ref["p1"] if ref else None,
                "p2_obtido": round(fit["p2"], 5) if fit else None,
                "p2_schinner": ref["p2"] if ref else None,
                "xC_obtido": (
                    round(fit["crossover"], 1)
                    if fit and fit["crossover"] is not None
                    else None
                ),
                "xC_schinner": ref["crossover"] if ref else None,
                "r2_mistura": round(fit["r2"], 5) if fit else None,
                "r2_geom_simples": round(fit["single_r2"], 5) if fit else None,
                "r2_embaralhado_geom": round(scr_fit["single_r2"], 5) if scr_fit else None,
            }
        )
    return pd.DataFrame(rows)


def compare_table3_folio_shuffling(
    orig_analyses: Mapping[str, dict],
    folio_shuf_analyses: Mapping[str, dict],
) -> pd.DataFrame:
    """Compara parâmetros Eq. (13) e x_C da Tabela 3 entre EVA original e fólios embaralhados."""
    rows: list[dict] = []
    for cond_name in TABLE3_SELECTED:
        if cond_name not in orig_analyses or cond_name not in folio_shuf_analyses:
            continue
        orig_fit = orig_analyses[cond_name].get("fit")
        shuf_fit = folio_shuf_analyses[cond_name].get("fit")
        xc_orig = orig_fit["crossover"] if orig_fit and orig_fit["crossover"] is not None else None
        xc_shuf = shuf_fit["crossover"] if shuf_fit and shuf_fit["crossover"] is not None else None
        rows.append(
            {
                "condicao": cond_name,
                "descricao": orig_analyses[cond_name].get("label", cond_name),
                "xC_schinner": TABLE3_SELECTED[cond_name]["crossover"],
                "xC_original": round(xc_orig, 2) if xc_orig is not None else None,
                "xC_folios_embaralhados": round(xc_shuf, 2) if xc_shuf is not None else None,
                "delta_xC": (
                    round(xc_shuf - xc_orig, 2)
                    if xc_orig is not None and xc_shuf is not None
                    else None
                ),
                "alpha_original": round(orig_fit["alpha"], 4) if orig_fit else None,
                "alpha_folios": round(shuf_fit["alpha"], 4) if shuf_fit else None,
                "r2_original": round(orig_fit["r2"], 5) if orig_fit else None,
                "r2_folios": round(shuf_fit["r2"], 5) if shuf_fit else None,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Diagnósticos metodológicos e limitações na estimação do expoente alpha
# ---------------------------------------------------------------------------


def _corpus_reference_alpha(cid: str) -> float:
    if cid == "eva" or cid.startswith("v101"):
        return float(TABLE2_SECTIONS["all"]["exponent"])
    return 0.5


def evaluate_lmin_sweep(
    corpus_summaries: Mapping[str, dict],
    corpus_arrays: Mapping[str, Mapping[str, np.ndarray]],
    *,
    lmin_grid: Sequence[int] = (10, 50, 100, 350, 1000, 2000, 3000, 5000, 8000, 10000, 15000),
) -> pd.DataFrame:
    """Varre o limite inferior l_min sobre curvas F(l) já calculadas de um ensemble."""
    if not corpus_summaries or not corpus_arrays:
        raise ValueError("Forneça sumários e matrizes não vazios do ensemble")

    ordered_lmins = sorted({int(x) for x in lmin_grid if int(x) >= 1})
    rows: list[dict] = []

    for cid, summary in corpus_summaries.items():
        if cid not in corpus_arrays:
            continue
        arrays = corpus_arrays[cid]
        lags = np.asarray(arrays["lags"], dtype=np.int64)
        f_trials = np.asarray(arrays["F_trials"], dtype=np.float64)
        l_max = int(lags[-1])
        ref_val = _corpus_reference_alpha(cid)
        base_seed = int(summary["parameters"]["base_seed"])

        for lmin in ordered_lmins:
            mask = (lags >= lmin) & (lags <= l_max)
            if int(np.sum(mask)) < 2:
                continue
            used_lags = lags[mask]
            x = np.log(used_lags.astype(np.float64))
            sub_f = f_trials[:, mask]
            if not np.all((sub_f > 0) & np.isfinite(sub_f)):
                continue
            y = np.log(sub_f)
            xc = x - float(np.mean(x))
            denom = float(xc @ xc)
            if denom <= 0.0:
                continue
            alphas = ((y - np.mean(y, axis=1, keepdims=True)) @ xc) / denom
            check = check_value_against_distribution(
                ref_val,
                alphas.tolist(),
                bootstrap_seed=base_seed + lmin,
            )
            st = check["stats"]
            rows.append(
                {
                    "corpus": cid,
                    "descricao": CORPUS_LABELS.get(cid, cid),
                    "l_min": lmin,
                    "l_max": l_max,
                    "primeiro_lag": int(used_lags[0]),
                    "pontos_ajuste": int(used_lags.size),
                    "razao_escalas": round(float(used_lags[-1] / used_lags[0]), 2),
                    "referencia": ref_val,
                    "alpha_mediana": round(st["median"], 4),
                    "alpha_p025": round(st["p025"], 4),
                    "alpha_p975": round(st["p975"], 4),
                    "largura_faixa_95": round(st["p975"] - st["p025"], 4),
                    "percentil_ref": round(check["empirical_percentile"], 1),
                    "na_faixa_95": check["in_empirical_95"],
                }
            )
    return pd.DataFrame(rows)


def evaluate_lmax_sensitivity(
    corpora: Mapping[str, PreparedCorpus],
    *,
    divisors: Sequence[int] = (20, 10, 5, 3),
    min_lag: int = 2000,
    num_tables: int = 60,
    base_seed: int = 2007,
    num_lags: int = 120,
    workers: int = 1,
) -> pd.DataFrame:
    """Avalia a sensibilidade de alpha ao limite superior l_max = floor(N / divisor)."""
    if not corpora:
        raise ValueError("Forneça ao menos um corpus")
    ordered_divs = sorted({int(d) for d in divisors if int(d) >= 2}, reverse=True)
    if not ordered_divs:
        raise ValueError("Forneça ao menos um divisor >= 2")
    min_div = min(ordered_divs)
    pool30 = list(FIVE_BIT_CODES.values())
    seeds = [int(base_seed) + i for i in range(int(num_tables))]
    rows: list[dict] = []

    for cid, corpus in corpora.items():
        symbols = corpus.symbols
        alphabet, symbol_ids = index_symbols(symbols)
        bit_count = 5 * len(symbols)
        walk_length = bit_count + 1
        max_lag_all = walk_length // min_div
        lag_array = np.asarray(
            logarithmic_lags(bit_count, max_lag=max_lag_all, num_lags=num_lags),
            dtype=np.int64,
        )
        shared, pool = uniform_alphabet_and_pool(
            symbols, has_atomic_tokens=corpus.symbol_tokens is not None
        )

        def _one_seed(seed: int) -> dict[int, float]:
            tbl = sample_code_table(
                symbols,
                mode="uniform",
                seed=seed,
                shared_alphabet=shared,
                code_pool=pool,
            )
            steps = mapping_to_step_table(alphabet, tbl["mapping"])[symbol_ids].reshape(-1)
            f_vals = _fluctuation_values_from_steps(steps, lag_array)
            out: dict[int, float] = {}
            for div in ordered_divs:
                fit = _fit_power_law_arrays(
                    lag_array, f_vals, min_lag=int(min_lag), max_lag=walk_length // div
                )
                if fit is not None:
                    out[div] = fit["exponent"]
            return out

        if int(workers) > 1:
            with ThreadPoolExecutor(max_workers=int(workers)) as ex:
                trial_dicts = list(ex.map(_one_seed, seeds))
        else:
            trial_dicts = [_one_seed(s) for s in seeds]

        ref_val = _corpus_reference_alpha(cid)
        med_n10: float | None = None
        corpus_rows: list[dict] = []
        for div in ordered_divs:
            alphas = [d[div] for d in trial_dicts if div in d]
            if len(alphas) < 2:
                continue
            check = check_value_against_distribution(
                ref_val, alphas, bootstrap_seed=int(base_seed) + div
            )
            st = check["stats"]
            if div == 10:
                med_n10 = st["median"]
            corpus_rows.append(
                {
                    "corpus": cid,
                    "descricao": CORPUS_LABELS.get(cid, cid),
                    "l_max_regra": f"N/{div}",
                    "divisor": div,
                    "l_min": int(min_lag),
                    "l_max": walk_length // div,
                    "N_tabelas": len(alphas),
                    "referencia": ref_val,
                    "alpha_mediana": round(st["median"], 4),
                    "alpha_p025": round(st["p025"], 4),
                    "alpha_p975": round(st["p975"], 4),
                    "largura_faixa_95": round(st["p975"] - st["p025"], 4),
                    "percentil_ref": round(check["empirical_percentile"], 1),
                    "na_faixa_95": check["in_empirical_95"],
                    "_med_raw": st["median"],
                }
            )
        for row in corpus_rows:
            raw_med = row.pop("_med_raw")
            row["delta_vs_N10"] = (
                round(raw_med - med_n10, 4) if med_n10 is not None else None
            )
            rows.append(row)
    return pd.DataFrame(rows)


def _token_symbol_units(corpus: PreparedCorpus) -> list[list[str]]:
    if corpus.symbol_tokens is not None:
        return [list(tok) for tok in corpus.symbol_tokens]
    return [list(tok) for tok in corpus.tokens]


def _group_contiguous_blocks(
    token_units: list[list[str]],
    keys: Sequence[str],
) -> list[list[str]]:
    blocks: list[list[str]] = []
    cur_key: str | None = None
    cur_syms: list[str] = []
    for syms, key in zip(token_units, keys):
        if key != cur_key:
            if cur_syms:
                blocks.append(cur_syms)
            cur_key = key
            cur_syms = list(syms)
        else:
            cur_syms.extend(syms)
    if cur_syms:
        blocks.append(cur_syms)
    return blocks


def _extract_structural_blocks(
    corpus: PreparedCorpus,
    *,
    block_tokens: int = 500,
) -> tuple[str, list[list[str]], list[list[str]]]:
    """Agrupa símbolos em blocos macroscópicos (fólios/capítulos/blocos) e em linhas."""
    token_units = _token_symbol_units(corpus)
    locs = corpus.locations
    if locs and str(locs[0]).startswith("<f") and "." in str(locs[0]):
        macro_keys = [str(loc).split(".")[0] for loc in locs]
        macro_label = "folios_embaralhados"
        macro_blocks = _group_contiguous_blocks(token_units, macro_keys)
    elif locs and ":line:" in str(locs[0]):
        macro_keys = [str(loc).split(":line:")[0] for loc in locs]
        macro_label = "capitulos_embaralhados"
        macro_blocks = _group_contiguous_blocks(token_units, macro_keys)
    else:
        step = max(1, int(block_tokens))
        macro_label = f"blocos_{step}tok_embaralhados"
        macro_blocks = [
            [s for tok in token_units[i : i + step] for s in tok]
            for i in range(0, len(token_units), step)
        ]

    line_blocks = _group_contiguous_blocks(token_units, [str(loc) for loc in locs])
    return macro_label, macro_blocks, line_blocks


def evaluate_structural_shuffling(
    corpora: Mapping[str, PreparedCorpus],
    *,
    num_tables: int = 60,
    base_seed: int = 2007,
    shuffle_seed: int = 2007,
    num_lags: int = 100,
    fit_min_lags: Sequence[int] = (2000, 5000, 10000),
    block_tokens: int = 500,
    include_lines: bool = True,
    include_tokens: bool = True,
    include_dfa1: bool = False,
    dfa_num_lags: int = 45,
    workers: int = 1,
) -> pd.DataFrame:
    """Testa não-estacionariedade macroscópica embaralhando fólios/capítulos/linhas/tokens com N fixo.

    Mantém exatamente o mesmo comprimento de caminhada N e a composição interna de cada
    unidade (fólio/capítulo/linha/token), isolando o quanto de alpha provém do agrupamento
    macroscópico versus correlações locais.
    """
    if not corpora:
        raise ValueError("Forneça ao menos um corpus")

    pool30 = list(FIVE_BIT_CODES.values())
    seeds = [int(base_seed) + i for i in range(int(num_tables))]
    ordered_mins = sorted({int(m) for m in fit_min_lags if int(m) >= 1})
    rows: list[dict] = []

    for cid, corpus in corpora.items():
        orig_symbols = corpus.symbols
        token_units = _token_symbol_units(corpus)
        macro_label, macro_blocks, line_blocks = _extract_structural_blocks(
            corpus, block_tokens=block_tokens
        )

        rng = random.Random(int(shuffle_seed))
        variants: list[tuple[str, str, int, list[str]]] = [
            ("original", "Ordem original", len(macro_blocks), orig_symbols)
        ]

        shuf_macro = list(macro_blocks)
        rng.shuffle(shuf_macro)
        variants.append(
            (
                "macro_embaralhado",
                macro_label.replace("_", " ").capitalize(),
                len(macro_blocks),
                [s for blk in shuf_macro for s in blk],
            )
        )

        if include_lines and len(line_blocks) > 1:
            shuf_lines = list(line_blocks)
            rng.shuffle(shuf_lines)
            variants.append(
                (
                    "linhas_embaralhadas",
                    "Linhas embaralhadas",
                    len(line_blocks),
                    [s for blk in shuf_lines for s in blk],
                )
            )

        if include_tokens and len(token_units) > 1:
            shuf_tokens = list(token_units)
            rng.shuffle(shuf_tokens)
            variants.append(
                (
                    "tokens_embaralhados",
                    "Tokens embaralhados",
                    len(token_units),
                    [s for tok in shuf_tokens for s in tok],
                )
            )

        shared, pool = uniform_alphabet_and_pool(
            orig_symbols, has_atomic_tokens=corpus.symbol_tokens is not None
        )
        bit_count = 5 * len(orig_symbols)
        walk_length = bit_count + 1
        l_max = walk_length // 10
        lag_array = np.asarray(
            logarithmic_lags(bit_count, max_lag=l_max, num_lags=num_lags), dtype=np.int64
        )
        dfa_lags = (
            np.asarray(logarithmic_lags(bit_count, max_lag=l_max, num_lags=dfa_num_lags), dtype=np.int64)
            if include_dfa1
            else None
        )

        orig_medians: dict[tuple[str, int], float] = {}
        corpus_rows: list[dict] = []

        for var_key, var_desc, n_units, syms in variants:
            if len(syms) != len(orig_symbols):
                raise RuntimeError("O embaralhamento estrutural deve preservar exatamente N")
            alphabet, symbol_ids = index_symbols(syms)

            def _eval_seed(seed: int) -> dict[tuple[str, int], float]:
                tbl = sample_code_table(
                    syms,
                    mode="uniform",
                    seed=seed,
                    shared_alphabet=shared,
                    code_pool=pool,
                )
                steps = mapping_to_step_table(alphabet, tbl["mapping"])[symbol_ids].reshape(-1)
                f_vals = _fluctuation_values_from_steps(steps, lag_array)
                out: dict[tuple[str, int], float] = {}
                for ml in ordered_mins:
                    fit = _fit_power_law_arrays(lag_array, f_vals, min_lag=ml, max_lag=l_max)
                    if fit is not None:
                        out[("F(l)", ml)] = fit["exponent"]
                if dfa_lags is not None:
                    d_vals = _dfa1_values_from_steps(steps, dfa_lags)
                    for ml in ordered_mins:
                        dfit = _fit_power_law_arrays(dfa_lags, d_vals, min_lag=ml, max_lag=l_max)
                        if dfit is not None:
                            out[("DFA-1", ml)] = dfit["exponent"]
                return out

            if int(workers) > 1:
                with ThreadPoolExecutor(max_workers=int(workers)) as ex:
                    trial_res = list(ex.map(_eval_seed, seeds))
            else:
                trial_res = [_eval_seed(s) for s in seeds]

            methods = ("F(l)", "DFA-1") if dfa_lags is not None else ("F(l)",)
            for method in methods:
                for ml in ordered_mins:
                    vals = [r[(method, ml)] for r in trial_res if (method, ml) in r]
                    if len(vals) < 2:
                        continue
                    st = distribution_summary(vals, bootstrap_seed=int(base_seed) + ml)
                    if var_key == "original":
                        orig_medians[(method, ml)] = st["median"]
                    corpus_rows.append(
                        {
                            "corpus": cid,
                            "descricao": CORPUS_LABELS.get(cid, cid),
                            "variante": var_key,
                            "descricao_variante": var_desc,
                            "unidades_permutadas": n_units,
                            "walk_length": walk_length,
                            "metodo": method,
                            "l_min": ml,
                            "l_max": l_max,
                            "N_tabelas": len(vals),
                            "alpha_mediana": round(st["median"], 4),
                            "alpha_p025": round(st["p025"], 4),
                            "alpha_p975": round(st["p975"], 4),
                            "largura_faixa_95": round(st["p975"] - st["p025"], 4),
                            "_med_raw": st["median"],
                        }
                    )

        for row in corpus_rows:
            raw_med = row.pop("_med_raw")
            base_med = orig_medians.get((row["metodo"], row["l_min"]))
            row["delta_vs_original"] = (
                round(raw_med - base_med, 4) if base_med is not None else None
            )
            rows.append(row)

    return pd.DataFrame(rows)


def _block_bounds_from_lengths(lengths: Sequence[int]) -> np.ndarray:
    """Converte comprimentos de blocos contíguos em limites [início, fim) no eixo de símbolos."""
    ends = np.cumsum(np.asarray(lengths, dtype=np.int64))
    starts = np.concatenate(([0], ends[:-1]))
    return np.stack([starts, ends], axis=1)


def fixed_symbol_block_lengths(corpus: PreparedCorpus, block_symbols: int) -> list[int]:
    """Particiona o corpus em blocos contíguos de ~``block_symbols`` símbolos.

    Os cortes respeitam fronteiras de token: um bloco é fechado assim que acumula
    ao menos ``block_symbols`` símbolos. O último bloco pode ser menor.
    """
    if int(block_symbols) < 1:
        raise ValueError("block_symbols deve ser >= 1")
    lengths: list[int] = []
    cur = 0
    for tok in _token_symbol_units(corpus):
        cur += len(tok)
        if cur >= int(block_symbols):
            lengths.append(cur)
            cur = 0
    if cur:
        lengths.append(cur)
    return lengths


def evaluate_matched_block_shuffling(
    corpora: Mapping[str, PreparedCorpus],
    *,
    block_bits: Sequence[int] = (4200, 13500),
    include_natural_units: bool = True,
    natural_block_tokens: int = 500,
    num_tables: int = 60,
    base_seed: int = 2007,
    num_lags: int = 100,
    fit_min_lags: Sequence[int] = (2000, 10000),
    mode: str = "uniform",
    workers: int = 1,
    return_samples: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Embaralhamento macroscópico com blocos de MESMO tamanho em bits para todos os corpora.

    Corrige o confundimento de ``evaluate_structural_shuffling``, em que cada corpus é
    embaralhado em sua unidade natural (fólios de ~4.200 bits na EVA vs. capítulos de
    ~10.000–15.000 bits nos controles). Aqui, para cada tamanho-alvo em ``block_bits``,
    todos os corpora são cortados em blocos contíguos de ~``block_bits / 5`` símbolos
    (respeitando fronteiras de token) e a ordem dos blocos é permutada.

    Cada semente ``s`` sorteia uma tabela de 5 bits e, com um gerador próprio por
    (semente, corpus), uma permutação independente dos blocos, de modo que a dispersão reportada
    inclui a variabilidade entre permutações (e não apenas entre tabelas). A mesma
    tabela é usada para todas as variantes de uma semente (comparação pareada).
    """
    if not corpora:
        raise ValueError("Forneça ao menos um corpus")
    targets = sorted({int(b) for b in block_bits})
    if any(b < 5 for b in targets):
        raise ValueError("block_bits deve ser >= 5")
    seeds = [int(base_seed) + i for i in range(int(num_tables))]
    ordered_mins = sorted({int(m) for m in fit_min_lags if int(m) >= 1})
    summary_rows: list[dict] = []
    sample_rows: list[dict] = []

    for cid, corpus in corpora.items():
        orig_symbols = corpus.symbols
        alphabet, symbol_ids = index_symbols(orig_symbols)
        bit_count = 5 * len(orig_symbols)
        walk_length = bit_count + 1
        l_max = walk_length // 10
        lag_array = np.asarray(
            logarithmic_lags(bit_count, max_lag=l_max, num_lags=num_lags), dtype=np.int64
        )

        variants: list[tuple[str, str, int | None, np.ndarray | None]] = [
            ("original", "Ordem original", None, None)
        ]
        if include_natural_units:
            macro_label, macro_blocks, _ = _extract_structural_blocks(
                corpus, block_tokens=natural_block_tokens
            )
            variants.append(
                (
                    "unidades_naturais",
                    macro_label.replace("_", " ").capitalize(),
                    None,
                    _block_bounds_from_lengths([len(b) for b in macro_blocks]),
                )
            )
        for target in targets:
            lengths = fixed_symbol_block_lengths(corpus, max(1, round(target / 5)))
            variants.append(
                (
                    f"blocos_{target}_bits",
                    f"Blocos de ~{target} bits embaralhados",
                    target,
                    _block_bounds_from_lengths(lengths),
                )
            )

        if mode == "uniform":
            shared, pool = uniform_alphabet_and_pool(
                orig_symbols, has_atomic_tokens=corpus.symbol_tokens is not None
            )
        else:
            shared, pool = None, None

        def _eval_seed(seed: int) -> dict[tuple[str, int], float]:
            tbl = sample_code_table(
                orig_symbols, mode=mode, seed=seed, shared_alphabet=shared, code_pool=pool
            )
            step_table = mapping_to_step_table(alphabet, tbl["mapping"])
            # Semente própria por (semente, corpus): permutações independentes da tabela e
            # entre corpora, mas reprodutíveis.
            rng = random.Random(f"blocos:{int(seed)}:{cid}")
            out: dict[tuple[str, int], float] = {}
            for var_key, _desc, _target, bounds in variants:
                if bounds is None:
                    ids = symbol_ids
                else:
                    order = list(range(len(bounds)))
                    rng.shuffle(order)
                    ids = np.concatenate([symbol_ids[bounds[i, 0] : bounds[i, 1]] for i in order])
                    if len(ids) != len(symbol_ids):
                        raise RuntimeError("O embaralhamento por blocos deve preservar exatamente N")
                steps = step_table[ids].reshape(-1)
                f_vals = _fluctuation_values_from_steps(steps, lag_array)
                for ml in ordered_mins:
                    fit = _fit_power_law_arrays(lag_array, f_vals, min_lag=ml, max_lag=l_max)
                    if fit is not None:
                        out[(var_key, ml)] = fit["exponent"]
            return out

        if int(workers) > 1:
            with ThreadPoolExecutor(max_workers=int(workers)) as ex:
                trial_res = list(ex.map(_eval_seed, seeds))
        else:
            trial_res = [_eval_seed(s) for s in seeds]

        orig_medians: dict[int, float] = {}
        for var_key, var_desc, target, bounds in variants:
            n_blocks = int(len(bounds)) if bounds is not None else 1
            mean_bits = round(bit_count / n_blocks) if bounds is not None else bit_count
            for ml in ordered_mins:
                vals = [r[(var_key, ml)] for r in trial_res if (var_key, ml) in r]
                for seed, r in zip(seeds, trial_res):
                    if (var_key, ml) in r:
                        sample_rows.append(
                            {
                                "corpus": cid,
                                "variante": var_key,
                                "l_min": ml,
                                "seed": seed,
                                "alpha": r[(var_key, ml)],
                            }
                        )
                if len(vals) < 2:
                    continue
                st = distribution_summary(vals, bootstrap_seed=int(base_seed) + ml)
                if var_key == "original":
                    orig_medians[ml] = st["median"]
                base = orig_medians.get(ml)
                summary_rows.append(
                    {
                        "corpus": cid,
                        "descricao": CORPUS_LABELS.get(cid, cid),
                        "variante": var_key,
                        "descricao_variante": var_desc,
                        "bits_alvo_por_bloco": target,
                        "n_blocos": n_blocks,
                        "bits_medios_por_bloco": mean_bits,
                        "walk_length": walk_length,
                        "modo_tabela": mode,
                        "l_min": ml,
                        "l_max": l_max,
                        "N_tabelas": len(vals),
                        "alpha_mediana": round(st["median"], 4),
                        "alpha_p025": round(st["p025"], 4),
                        "alpha_p975": round(st["p975"], 4),
                        "delta_vs_original": (
                            round(st["median"] - base, 4) if base is not None else None
                        ),
                    }
                )

    summary = pd.DataFrame(summary_rows)
    if return_samples:
        return summary, pd.DataFrame(sample_rows)
    return summary


def compare_shuffled_pairs(
    samples: pd.DataFrame,
    *,
    voynich: Sequence[str] = ("eva", "v101_native"),
    controls: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Separação pareada P(α_Voynich > α_controle) por variante de embaralhamento e l_min.

    Usa as amostras por semente de ``evaluate_matched_block_shuffling(return_samples=True)``;
    a mesma semente define a mesma tabela (e permutações independentes por corpus).
    """
    rows: list[dict] = []
    present = list(dict.fromkeys(samples["corpus"]))
    ctrl = [c for c in (controls or present) if c not in voynich and c in present]
    for (var_key, ml), grp in samples.groupby(["variante", "l_min"], sort=False):
        pivot = grp.pivot(index="seed", columns="corpus", values="alpha")
        for v in voynich:
            if v not in pivot:
                continue
            for c in ctrl:
                if c not in pivot:
                    continue
                pair = pivot[[v, c]].dropna()
                if pair.empty:
                    continue
                diff = pair[v] - pair[c]
                rows.append(
                    {
                        "variante": var_key,
                        "l_min": int(ml),
                        "voynich": v,
                        "controle": c,
                        "N_pares": int(len(pair)),
                        "p_voynich_maior": round(float((diff > 0).mean()), 4),
                        "delta_mediano": round(float(diff.median()), 4),
                    }
                )
    return pd.DataFrame(rows)


def evaluate_alpha_estimators(
    corpora: Mapping[str, PreparedCorpus],
    *,
    num_tables: int = 60,
    base_seed: int = 2007,
    num_lags: int = 100,
    dfa_num_lags: int = 45,
    include_two_regime: bool = True,
    workers: int = 1,
) -> pd.DataFrame:
    """Compara estimadores alternativos de alpha sob as mesmas tabelas de 5 bits.

    Avalia: OLS [2k, N/10], OLS [5k, N/10], WLS 1/l [2k, N/10], ajuste não linear
    de dois regimes [10, N/10] (opcional), DFA-1 [2k, N/10] e DFA-1 [100, N/10].
    """
    if not corpora:
        raise ValueError("Forneça ao menos um corpus")

    pool30 = list(FIVE_BIT_CODES.values())
    seeds = [int(base_seed) + i for i in range(int(num_tables))]
    estimator_order = [
        ("ols_2k", "OLS [2k, N/10]"),
        ("ols_5k", "OLS [5k, N/10]"),
        ("wls_2k", "WLS 1/l [2k, N/10]"),
    ]
    if include_two_regime:
        estimator_order.append(("two_regime", "Dois regimes [10, N/10]"))
    estimator_order.extend(
        [
            ("dfa1_2k", "DFA-1 [2k, N/10]"),
            ("dfa1_100", "DFA-1 [100, N/10]"),
        ]
    )

    rows: list[dict] = []
    for cid, corpus in corpora.items():
        symbols = corpus.symbols
        alphabet, symbol_ids = index_symbols(symbols)
        bit_count = 5 * len(symbols)
        l_max = (bit_count + 1) // 10
        lag_array = np.asarray(
            logarithmic_lags(bit_count, max_lag=l_max, num_lags=num_lags), dtype=np.int64
        )
        dfa_lags = np.asarray(
            logarithmic_lags(bit_count, max_lag=l_max, num_lags=dfa_num_lags), dtype=np.int64
        )
        shared, pool = uniform_alphabet_and_pool(
            symbols, has_atomic_tokens=corpus.symbol_tokens is not None
        )

        def _eval_seed(seed: int) -> dict[str, float]:
            tbl = sample_code_table(
                symbols,
                mode="uniform",
                seed=seed,
                shared_alphabet=shared,
                code_pool=pool,
            )
            steps = mapping_to_step_table(alphabet, tbl["mapping"])[symbol_ids].reshape(-1)
            f_vals = _fluctuation_values_from_steps(steps, lag_array)
            d_vals = _dfa1_values_from_steps(steps, dfa_lags)
            out: dict[str, float] = {}
            for key, fit in [
                ("ols_2k", _fit_power_law_arrays(lag_array, f_vals, min_lag=2000, max_lag=l_max)),
                ("ols_5k", _fit_power_law_arrays(lag_array, f_vals, min_lag=5000, max_lag=l_max)),
                ("wls_2k", _fit_power_law_wls_arrays(lag_array, f_vals, min_lag=2000, max_lag=l_max)),
                ("dfa1_2k", _fit_power_law_arrays(dfa_lags, d_vals, min_lag=2000, max_lag=l_max)),
                ("dfa1_100", _fit_power_law_arrays(dfa_lags, d_vals, min_lag=100, max_lag=l_max)),
            ]:
                if fit is not None:
                    out[key] = fit["exponent"]
            if include_two_regime:
                tr = _fit_two_regime_arrays(
                    lag_array,
                    f_vals,
                    one_fraction=tbl["one_fraction"],
                    min_lag=10,
                    max_lag=l_max,
                )
                if tr is not None:
                    out["two_regime"] = tr["exponent"]
            return out

        if int(workers) > 1:
            with ThreadPoolExecutor(max_workers=int(workers)) as ex:
                trial_dicts = list(ex.map(_eval_seed, seeds))
        else:
            trial_dicts = [_eval_seed(s) for s in seeds]

        ref_val = _corpus_reference_alpha(cid)
        ols_width: float | None = None
        corpus_rows: list[dict] = []
        for idx, (ekey, elabel) in enumerate(estimator_order):
            vals = [d[ekey] for d in trial_dicts if ekey in d]
            if len(vals) < 2:
                continue
            check = check_value_against_distribution(
                ref_val, vals, bootstrap_seed=int(base_seed) + idx
            )
            st = check["stats"]
            width = st["p975"] - st["p025"]
            if ekey == "ols_2k":
                ols_width = width
            corpus_rows.append(
                {
                    "corpus": cid,
                    "descricao": CORPUS_LABELS.get(cid, cid),
                    "estimador": ekey,
                    "descricao_estimador": elabel,
                    "N_tabelas": len(vals),
                    "referencia": ref_val,
                    "alpha_mediana": round(st["median"], 4),
                    "alpha_p025": round(st["p025"], 4),
                    "alpha_p975": round(st["p975"], 4),
                    "largura_faixa_95": round(width, 4),
                    "percentil_ref": round(check["empirical_percentile"], 1),
                    "na_faixa_95": check["in_empirical_95"],
                    "_width_raw": width,
                }
            )
        for row in corpus_rows:
            raw_w = row.pop("_width_raw")
            row["razao_largura_vs_ols2k"] = (
                round(raw_w / ols_width, 3) if ols_width and ols_width > 0 else None
            )
            rows.append(row)

    return pd.DataFrame(rows)


def evaluate_spaces_sensitivity(
    corpora: Mapping[str, PreparedCorpus],
    *,
    num_tables: int = 60,
    base_seed: int = 2007,
    num_lags: int = 100,
    min_lag: int = 2000,
    workers: int = 1,
) -> pd.DataFrame:
    """Compara o efeito de incluir ou omitir espaços entre palavras como símbolo na codificação."""
    if not corpora:
        raise ValueError("Forneça ao menos um corpus")

    pool30 = list(FIVE_BIT_CODES.values())
    pool32 = [f"{i:05b}" for i in range(32)]
    seeds = [int(base_seed) + i for i in range(int(num_tables))]
    rows: list[dict] = []

    for cid, corpus in corpora.items():
        if corpus.symbol_tokens is not None:
            continue
        med_no_space: float | None = None
        corpus_rows: list[dict] = []
        for include_sp in (False, True):
            syms = list(" ".join(corpus.tokens)) if include_sp else corpus.symbols
            alphabet, symbol_ids = index_symbols(syms)
            bit_count = 5 * len(syms)
            l_max = (bit_count + 1) // 10
            lag_array = np.asarray(
                logarithmic_lags(bit_count, max_lag=l_max, num_lags=num_lags), dtype=np.int64
            )
            base_shared, base_pool = uniform_alphabet_and_pool(
                corpus.symbols, has_atomic_tokens=False
            )
            if base_shared is None:
                continue
            shared = (base_shared + [" "]) if include_sp else base_shared
            pool = pool32 if include_sp else (base_pool or pool30)

            def _eval_seed(seed: int) -> float | None:
                tbl = sample_code_table(
                    syms,
                    mode="uniform",
                    seed=seed,
                    shared_alphabet=shared,
                    code_pool=pool,
                )
                steps = mapping_to_step_table(alphabet, tbl["mapping"])[symbol_ids].reshape(-1)
                f_vals = _fluctuation_values_from_steps(steps, lag_array)
                fit = _fit_power_law_arrays(lag_array, f_vals, min_lag=int(min_lag), max_lag=l_max)
                return fit["exponent"] if fit is not None else None

            if int(workers) > 1:
                with ThreadPoolExecutor(max_workers=int(workers)) as ex:
                    vals = [v for v in ex.map(_eval_seed, seeds) if v is not None]
            else:
                vals = [v for s in seeds if (v := _eval_seed(s)) is not None]

            if len(vals) < 2:
                continue
            st = distribution_summary(vals, bootstrap_seed=int(base_seed) + int(include_sp))
            if not include_sp:
                med_no_space = st["median"]
            corpus_rows.append(
                {
                    "corpus": cid,
                    "descricao": CORPUS_LABELS.get(cid, cid),
                    "incluir_espacos": include_sp,
                    "walk_length": bit_count + 1,
                    "N_tabelas": len(vals),
                    "alpha_mediana": round(st["median"], 4),
                    "alpha_p025": round(st["p025"], 4),
                    "alpha_p975": round(st["p975"], 4),
                    "largura_faixa_95": round(st["p975"] - st["p025"], 4),
                    "_med_raw": st["median"],
                }
            )
        for row in corpus_rows:
            raw_med = row.pop("_med_raw")
            row["delta_vs_sem_espaco"] = (
                round(raw_med - med_no_space, 4) if med_no_space is not None else None
            )
            rows.append(row)

    return pd.DataFrame(rows)


def evaluate_table_mode_equivalence(
    summaries_a: Mapping[str, dict],
    arrays_a: Mapping[str, Mapping[str, np.ndarray]],
    summaries_b: Mapping[str, dict],
    arrays_b: Mapping[str, Mapping[str, np.ndarray]],
    *,
    fit_min_lags: Sequence[int] = (2000, 5000),
    tost_margin: float = 0.01,
) -> pd.DataFrame:
    """Executa bateria estatística de equivalência entre dois ensembles de tabelas (ex.: uniform vs. frequency_rank).

    Calcula KS de duas amostras, Mann-Whitney U, distância de Wasserstein-1, teste
    formal de equivalência TOST (margem ±``tost_margin`` em α) e desvio relativo em F(l).
    """
    common = [cid for cid in summaries_a if cid in summaries_b and cid in arrays_a and cid in arrays_b]
    if not common:
        raise ValueError("Nenhum corpus em comum encontrado entre os dois ensembles")

    rows: list[dict] = []
    for min_lag in fit_min_lags:
        key = str(min_lag)
        for cid in common:
            arr_a = np.asarray(
                [t["fits"][key]["exponent"] for t in summaries_a[cid]["trials"] if key in t["fits"]],
                dtype=np.float64,
            )
            arr_b = np.asarray(
                [t["fits"][key]["exponent"] for t in summaries_b[cid]["trials"] if key in t["fits"]],
                dtype=np.float64,
            )
            if arr_a.size < 2 or arr_b.size < 2:
                continue

            ks = ks_2samp(arr_b, arr_a)
            mw = mannwhitneyu(arr_b, arr_a, alternative="two-sided")
            w1 = float(wasserstein_distance(arr_b, arr_a))

            diff_mean = float(np.mean(arr_b) - np.mean(arr_a))
            va = float(np.var(arr_a, ddof=1)) / arr_a.size
            vb = float(np.var(arr_b, ddof=1)) / arr_b.size
            se = float(np.sqrt(va + vb))
            if se == 0.0:
                p_tost = 0.0
                ci90_lo, ci90_hi = 0.0, 0.0
            else:
                df_w = (va + vb) ** 2 / (va**2 / (arr_a.size - 1) + vb**2 / (arr_b.size - 1))
                p_low = float(student_t.sf((diff_mean + float(tost_margin)) / se, df_w))
                p_high = float(student_t.cdf((diff_mean - float(tost_margin)) / se, df_w))
                p_tost = max(p_low, p_high)
                crit = float(student_t.ppf(0.95, df_w))
                ci90_lo, ci90_hi = diff_mean - crit * se, diff_mean + crit * se

            f_med_a = np.asarray(arrays_a[cid]["F_median"], dtype=np.float64)
            f_med_b = np.asarray(arrays_b[cid]["F_median"], dtype=np.float64)
            rel_f_pct = (
                float(np.median(np.abs(f_med_b - f_med_a) / f_med_a) * 100.0)
                if f_med_a.shape == f_med_b.shape and np.all(f_med_a > 0)
                else float("nan")
            )

            rows.append(
                {
                    "corpus": cid,
                    "descricao": CORPUS_LABELS.get(cid, cid),
                    "l_min": int(min_lag),
                    "N_a": int(arr_a.size),
                    "N_b": int(arr_b.size),
                    "delta_mediana": round(float(np.median(arr_b) - np.median(arr_a)), 4),
                    "delta_media": round(diff_mean, 4),
                    "ci90_diff_low": round(ci90_lo, 4),
                    "ci90_diff_high": round(ci90_hi, 4),
                    "ks_D": round(float(ks.statistic), 4),
                    "ks_p": round(float(ks.pvalue), 4),
                    "mw_p": round(float(mw.pvalue), 4),
                    "wasserstein_1": round(w1, 4),
                    "tost_margem": float(tost_margin),
                    "tost_p": float(p_tost),
                    "equivalente_tost_005": bool(p_tost < 0.05),
                    "p1_media_a": round(float(summaries_a[cid]["one_fraction_summary"]["mean"]), 4),
                    "p1_media_b": round(float(summaries_b[cid]["one_fraction_summary"]["mean"]), 4),
                    "desvio_mediano_F_pct": round(rel_f_pct, 2),
                }
            )
    return pd.DataFrame(rows)


def compare_truncated_ensembles(
    full_summaries: Mapping[str, dict],
    trunc_summaries: Mapping[str, dict],
    *,
    trunc_arrays: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    fit_min_lag: int = 2000,
    common_max_lag: int | None = None,
) -> pd.DataFrame:
    """Compara o expoente alpha de corpora originais vs. truncados sob o mesmo modo de tabela."""
    key = str(fit_min_lag)
    rows: list[dict] = []
    for cid in trunc_summaries:
        if cid not in full_summaries:
            continue
        f_sum = full_summaries[cid]
        t_sum = trunc_summaries[cid]
        if key not in f_sum["alpha_summary"] or key not in t_sum["alpha_summary"]:
            continue
        fa = f_sum["alpha_summary"][key]
        ta = t_sum["alpha_summary"][key]
        row: dict = {
            "corpus": cid,
            "descricao": CORPUS_LABELS.get(cid, cid),
            "walk_length_original": int(f_sum["parameters"]["walk_length"]),
            "walk_length_truncado": int(t_sum["parameters"]["walk_length"]),
            "l_max_truncado": int(t_sum["parameters"]["lag_max"]),
            "alpha_orig_med": round(fa["median"], 4),
            "alpha_orig_p025": round(fa["p025"], 4),
            "alpha_orig_p975": round(fa["p975"], 4),
            "alpha_trunc_med": round(ta["median"], 4),
            "alpha_trunc_p025": round(ta["p025"], 4),
            "alpha_trunc_p975": round(ta["p975"], 4),
            "largura_95_trunc": round(ta["p975"] - ta["p025"], 4),
            "delta_mediana": round(ta["median"] - fa["median"], 4),
        }
        if trunc_arrays is not None and common_max_lag is not None and cid in trunc_arrays:
            lags = np.asarray(trunc_arrays[cid]["lags"], dtype=np.int64)
            f_mat = np.asarray(trunc_arrays[cid]["F_trials"], dtype=np.float64)
            mask = (lags >= int(fit_min_lag)) & (lags <= int(common_max_lag))
            if int(np.sum(mask)) >= 2:
                x = np.log(lags[mask].astype(np.float64))
                y = np.log(f_mat[:, mask])
                xc = x - float(np.mean(x))
                alphas_c = ((y - np.mean(y, axis=1, keepdims=True)) @ xc) / float(xc @ xc)
                row["l_max_comum"] = int(common_max_lag)
                row["alpha_comum_med"] = round(float(np.median(alphas_c)), 4)
                row["alpha_comum_p025"] = round(float(np.quantile(alphas_c, 0.025)), 4)
                row["alpha_comum_p975"] = round(float(np.quantile(alphas_c, 0.975)), 4)
                row["delta_comum_vs_orig"] = round(float(np.median(alphas_c)) - fa["median"], 4)
        rows.append(row)
    return pd.DataFrame(rows)


def _token_unit_groups(
    corpus: PreparedCorpus,
    unit: str,
    *,
    block_tokens: int,
) -> list[np.ndarray]:
    """Índices de tokens agrupados por unidade contígua (fólio/capítulo, linha, bloco fixo ou texto inteiro)."""
    n = len(corpus.tokens)
    if unit == "global":
        return [np.arange(n)]
    if unit == "fixed":
        step = max(1, int(block_tokens))
        return [np.arange(i, min(i + step, n)) for i in range(0, n, step)]
    locs = [str(loc) for loc in corpus.locations]
    if len(locs) != n:
        raise ValueError("O corpus precisa de uma localização por token para agrupar unidades")
    if unit == "line":
        keys = locs
    elif unit == "natural":
        if locs and locs[0].startswith("<f") and "." in locs[0]:
            keys = [loc.split(".")[0] for loc in locs]
        elif locs and ":line:" in locs[0]:
            keys = [loc.split(":line:")[0] for loc in locs]
        else:
            return _token_unit_groups(corpus, "fixed", block_tokens=block_tokens)
    else:
        raise ValueError("unit deve ser 'natural', 'fixed', 'line' ou 'global'")
    groups: list[np.ndarray] = []
    start = 0
    for i in range(1, n + 1):
        if i == n or keys[i] != keys[start]:
            groups.append(np.arange(start, i))
            start = i
    return groups


def evaluate_within_unit_token_shuffling(
    corpora: Mapping[str, PreparedCorpus],
    *,
    units: Sequence[str] = ("natural", "fixed", "line", "global"),
    natural_block_tokens: int = 500,
    fixed_block_tokens: int = 170,
    num_shuffles: int = 50,
    seed: int = 2007,
    max_dissimilarity: float = 30.0,
) -> pd.DataFrame:
    """Parte 2 sob embaralhamento de tokens DENTRO de cada unidade (ordem das unidades preservada).

    Separa duas explicações para P0 >= P1:
    (a) memória sequencial (atração entre posições adjacentes), destruída pelo embaralhamento
        interno; e
    (b) concentração lexical na unidade (tokens similares agrupados no mesmo fólio/linha),
        preservada por ele.

    Para cada unidade reporta média e faixa 95% de P0, P1, P10 e P0/P1 entre ``num_shuffles``
    permutações e os p-valores unilaterais de permutação para "P0/P1 original > embaralhado"
    (atração sequencial), ``(1 + #{razão_emb >= razão_orig}) / (1 + num_shuffles)``, e para
    "P0/P1 original < embaralhado" (repulsão de adjacência), com ``<=`` no lugar de ``>=``.
    """
    if not corpora:
        raise ValueError("Forneça ao menos um corpus")
    if int(num_shuffles) < 1:
        raise ValueError("num_shuffles deve ser >= 1")
    max_gap = 10
    rows: list[dict] = []

    def _stats(gaps: np.ndarray) -> tuple[float, float, float]:
        _, _, probs = _gap_distribution(gaps, max_gap)
        return float(probs[0]), float(probs[1]), float(probs[10])

    for cid, corpus in corpora.items():
        tokens = _extract_token_sequences(corpus)
        vocab_map: dict = {}
        token_ids = np.empty(len(tokens), dtype=np.int32)
        for i, tok in enumerate(tokens):
            token_ids[i] = vocab_map.setdefault(tok, len(vocab_map))
        vocab = list(vocab_map.keys())
        neighbors = build_similarity_neighbors(vocab, max_dissimilarity=max_dissimilarity)
        p0_o, p1_o, p10_o = _stats(_scan_similar_gaps(token_ids, neighbors, len(vocab)))
        ratio_o = p0_o / p1_o if p1_o > 0 else float("nan")
        rows.append(
            {
                "corpus": cid,
                "descricao": CORPUS_LABELS.get(cid, cid),
                "unidade": "original",
                "n_unidades": None,
                "tokens_medios_por_unidade": None,
                "num_embaralhamentos": 0,
                "P0_media": round(p0_o, 4),
                "P0_p025": None,
                "P0_p975": None,
                "P1_media": round(p1_o, 4),
                "P10_media": round(p10_o, 4),
                "razao_P0_P1_media": round(ratio_o, 3),
                "razao_P0_P1_p025": None,
                "razao_P0_P1_p975": None,
                "p_perm_razao_original_maior": None,
                "p_perm_razao_original_menor": None,
            }
        )
        for unit in units:
            groups = _token_unit_groups(
                corpus,
                unit,
                block_tokens=fixed_block_tokens if unit == "fixed" else natural_block_tokens,
            )
            rng = np.random.default_rng(int(seed))
            p0s, p1s, p10s, ratios = [], [], [], []
            for _ in range(int(num_shuffles)):
                perm_ids = token_ids.copy()
                for grp in groups:
                    if len(grp) > 1:
                        perm_ids[grp] = rng.permutation(token_ids[grp])
                p0, p1, p10 = _stats(_scan_similar_gaps(perm_ids, neighbors, len(vocab)))
                p0s.append(p0)
                p1s.append(p1)
                p10s.append(p10)
                ratios.append(p0 / p1 if p1 > 0 else float("nan"))
            ratios_arr = np.asarray(ratios)
            exceed = int(np.sum(ratios_arr >= ratio_o))
            below = int(np.sum(ratios_arr <= ratio_o))
            rows.append(
                {
                    "corpus": cid,
                    "descricao": CORPUS_LABELS.get(cid, cid),
                    "unidade": unit,
                    "n_unidades": len(groups),
                    "tokens_medios_por_unidade": round(len(token_ids) / len(groups), 1),
                    "num_embaralhamentos": int(num_shuffles),
                    "P0_media": round(float(np.mean(p0s)), 4),
                    "P0_p025": round(float(np.quantile(p0s, 0.025)), 4),
                    "P0_p975": round(float(np.quantile(p0s, 0.975)), 4),
                    "P1_media": round(float(np.mean(p1s)), 4),
                    "P10_media": round(float(np.mean(p10s)), 4),
                    "razao_P0_P1_media": round(float(np.nanmean(ratios_arr)), 3),
                    "razao_P0_P1_p025": round(float(np.nanquantile(ratios_arr, 0.025)), 3),
                    "razao_P0_P1_p975": round(float(np.nanquantile(ratios_arr, 0.975)), 3),
                    "p_perm_razao_original_maior": round((1 + exceed) / (1 + int(num_shuffles)), 4),
                    "p_perm_razao_original_menor": round((1 + below) / (1 + int(num_shuffles)), 4),
                }
            )
    return pd.DataFrame(rows)
