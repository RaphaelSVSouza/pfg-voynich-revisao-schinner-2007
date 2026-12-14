"""Testes das tabelas de validação contra Schinner (2007) e das funções de plot."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import pytest

import pfg


def test_check_value_against_distribution_handles_extreme_values() -> None:
    samples = [0.50 + 0.01 * i for i in range(41)]
    inside = pfg.check_value_against_distribution(0.70, samples)
    outside = pfg.check_value_against_distribution(0.95, samples)
    assert inside["in_empirical_95"] is True
    assert outside["in_empirical_95"] is False

    extreme = pfg.check_value_against_distribution(100.0, [1.0, 1e200, 2.0, 3.0])
    assert np.isfinite(extreme["stats"]["std"])


def test_validation_dataframes_and_all_plots_return_figures(tmp_path: Path) -> None:
    eva_synth = pfg.PreparedCorpus(
        tokens=["daiin", "qokedy", "chedy", "shedy", "okal", "qokaiin"] * 120,
        locations=(
            ["<f1r.1>", "<f67r.1>", "<f75r.1>", "<f87r.1>", "<f103r.1>", "<f116r.1>"] * 120
        ),
        report={"character_count": 3960},
    )
    vulgate_synth = pfg.PreparedCorpus(
        tokens=["in", "principio", "creavit", "deus", "caelum", "terram"] * 120,
        locations=["line:1"] * 720,
        report={"character_count": 4320},
    )
    v101_nat_synth = pfg.PreparedCorpus(
        tokens=["@193;Aa", "b@193;9"] * 200,
        locations=["<f1r.1>"] * 400,
        report={"character_count": 1200},
        symbol_tokens=[["@193;", "A", "a"], ["b", "@193;", "9"]] * 200,
    )

    df_t1 = pfg.validate_table1(
        {"eva": eva_synth, "vulgate": vulgate_synth},
        {"eva": eva_synth, "vulgate": vulgate_synth, "v101_native": v101_nat_synth},
    )
    assert {"eva", "vulgate", "v101_native"}.issubset(set(df_t1["corpus"]))

    df_walk_len = pfg.validate_eva_sections_walk_length(eva_synth)
    assert len(df_walk_len) == 6

    corpora_map = {"eva": eva_synth, "vulgate": vulgate_synth, "v101_native": v101_nat_synth}
    c_sum, c_arr = pfg.evaluate_corpora_ensemble(
        corpora_map,
        mode="uniform",
        num_tables=4,
        num_lags=15,
        fit_min_lags=(20, 50),
        workers=2,
    )
    df_ctrl = pfg.validate_controls_exponent(c_sum, min_lags=(20, 50))
    assert len(df_ctrl) == 6

    # Testa todas as funções de plot verificando retorno de Figure e gravação opcional.
    walk_single = {
        "eva": pfg.analyze_random_walk(eva_synth, num_lags=15, fit_range=(20, 1000)),
        "vulgate": pfg.analyze_random_walk(vulgate_synth, num_lags=15, fit_range=(20, 1000)),
    }
    ac_batch = pfg.analyze_corpora_autocorrelation(
        {"eva": eva_synth, "vulgate": vulgate_synth}, max_lag=120
    )

    figs = [
        pfg.plots.plot_fluctuation_curves(walk_single, save_path=tmp_path / "f_single.png"),
        pfg.plots.plot_fluctuation_ensemble(c_sum, c_arr, fit_key="20", save_path=tmp_path / "f_ens.png"),
        pfg.plots.plot_corpus_dispersion_grid(c_sum, c_arr, save_path=tmp_path / "grid.png"),
        pfg.plots.plot_alpha_distributions(c_sum, fit_min_lag=20, save_path=tmp_path / "alpha.png"),
        pfg.plots.plot_autocorrelation(ac_batch, smooth_window=10, zoom=(20, 50), save_path=tmp_path / "ac.png"),
        pfg.plots.plot_autocorrelation_mean_policies(
            eva_synth, max_lag=120, smooth_window=10, save_path=tmp_path / "ac_mean.png"
        ),
    ]
    for fig in figs:
        assert isinstance(fig, Figure)
        plt.close(fig)

    for png_name in ("f_single.png", "f_ens.png", "grid.png", "alpha.png", "ac.png", "ac_mean.png"):
        assert (tmp_path / png_name).stat().st_size > 0


@pytest.mark.dados
def test_eva_sections_validation_and_forest_plot(tmp_path: Path) -> None:
    eva_real = pfg.load_corpus("eva", recipe="calibrated")

    sec_sum, sec_arr = pfg.evaluate_eva_sections_ensemble(
        eva_real, mode="uniform", num_tables=3, num_lags=40, workers=3
    )
    df_t2 = pfg.validate_table2_sections(sec_sum, sec_arr, range_key="adaptive")
    assert len(df_t2) == 6
    assert "alpha_na_faixa_95" in df_t2.columns

    fig_sec = pfg.plots.plot_table2_sections_ensemble(
        sec_sum, sec_arr, save_path=tmp_path / "sec.png"
    )
    fig_forest = pfg.plots.plot_validation_forest(
        {}, {}, sec_sum, sec_arr, save_path=tmp_path / "forest.png"
    )
    for fig in (fig_sec, fig_forest):
        assert isinstance(fig, Figure)
        plt.close(fig)
    assert (tmp_path / "sec.png").stat().st_size > 0
    assert (tmp_path / "forest.png").stat().st_size > 0


@pytest.mark.dados
def test_evaluate_lag_grid_sensitivity_returns_empirical_table() -> None:
    alice = pfg.load_corpus("alice", recipe="calibrated")
    df = pfg.evaluate_lag_grid_sensitivity(
        {"alice": alice},
        num_lags_grid=(25, 100, 300),
        include_linear=True,
        linear_points=100,
    )
    assert len(df) == 4
    assert set(df["tipo_grade"]) == {"logarítmica", "linear"}
    assert "delta_vs_log300" in df.columns
    # Na grade de referência mais densa (log 300), o delta é exatamente 0.
    ref_row = df[(df["tipo_grade"] == "logarítmica") & (df["num_lags_grade"] == 300)].iloc[0]
    assert ref_row["delta_vs_log300"] == 0.0


def test_slice_cache_convergence_and_n_comparison_plots(tmp_path: Path) -> None:
    corpus_a = pfg.PreparedCorpus(["abacdaef"] * 40, ["line:1"] * 40, {})
    corpus_b = pfg.PreparedCorpus(["efghabac"] * 40, ["line:1"] * 40, {})
    corpora = {"eva": corpus_a, "vulgate": corpus_b}

    # Primeira execução popula cache; segunda lê exatamente do cache.
    sum_full, arr_full = pfg.evaluate_corpora_ensemble(
        corpora, mode="uniform", num_tables=6, base_seed=2007, num_lags=15, fit_min_lags=(10, 20), cache_dir=tmp_path
    )
    sum_cached, arr_cached = pfg.evaluate_corpora_ensemble(
        corpora, mode="uniform", num_tables=6, base_seed=2007, num_lags=15, fit_min_lags=(10, 20), cache_dir=tmp_path
    )
    np.testing.assert_array_equal(arr_full["eva"]["F_trials"], arr_cached["eva"]["F_trials"])

    # Fatiamento [:4] deve coincidir exatamente com execução independente de num_tables=4.
    sum_sub, arr_sub = pfg.slice_corpora_ensemble(sum_full, arr_full, 4)
    sum_direct, arr_direct = pfg.evaluate_corpora_ensemble(
        corpora, mode="uniform", num_tables=4, base_seed=2007, num_lags=15, fit_min_lags=(10, 20)
    )
    np.testing.assert_array_equal(arr_sub["eva"]["F_trials"], arr_direct["eva"]["F_trials"])
    assert sum_sub["eva"]["alpha_summary"]["10"]["median"] == sum_direct["eva"]["alpha_summary"]["10"]["median"]

    df_conv = pfg.evaluate_ensemble_convergence(sum_full, sample_sizes=(2, 4, 6), fit_min_lag=10)
    assert len(df_conv) == 6
    fig1 = pfg.plots.plot_ensemble_convergence(df_conv, highlight_n=(4, 6), save_path=tmp_path / "conv.png")
    fig2 = pfg.plots.plot_ensemble_n_comparison(
        sum_sub, arr_sub, sum_full, arr_full, label_a="N=4", label_b="N=6", fit_key="10", save_path=tmp_path / "cmp.png"
    )
    for fig in (fig1, fig2):
        assert isinstance(fig, Figure)
        plt.close(fig)
    assert (tmp_path / "conv.png").stat().st_size > 0
    assert (tmp_path / "cmp.png").stat().st_size > 0


def test_dfa1_and_wls_exact_power_law() -> None:
    # Em uma lei de potência exata F(l) = 0.5 * l^0.75, OLS e WLS devem recuperar 0.75 exatamente.
    lags = [10, 20, 50, 100, 200, 500, 1000]
    curve = [{"lag": lag, "fluctuation": 0.5 * (lag ** 0.75)} for lag in lags]
    wls = pfg.fit_power_law_wls(curve, min_lag=10, max_lag=1000)
    assert wls["exponent"] == pytest.approx(0.75, abs=1e-10)
    assert wls["amplitude"] == pytest.approx(0.5, abs=1e-10)

    rng = np.random.default_rng(2007)
    bits = "".join(rng.choice(["0", "1"], size=4000))
    dfa = pfg.dfa1_fluctuation_curve(bits, [4, 8, 16, 32, 64, 128, 256])
    assert len(dfa) == 7
    assert all(p["fluctuation"] > 0 for p in dfa)


def test_methodological_sensitivity_suite_and_plots(tmp_path: Path) -> None:
    rng = np.random.default_rng(2007)
    vocab_a = ["daiin", "qokedy", "chedy", "okal", "shol", "chol"]
    vocab_b = ["otaiin", "shedy", "qokaiin", "dar", "dal", "ar"]
    # Dois blocos distintos para testar embaralhamento de fólios e capítulos com N constante.
    eva_toks = [vocab_a[i % len(vocab_a)] for i in range(600)] + [
        vocab_b[i % len(vocab_b)] for i in range(600)
    ]
    eva_locs = [f"<f{(i // 50) + 1}r.P1.{(i // 10) + 1};A>" for i in range(1200)]
    eva_synth = pfg.PreparedCorpus(eva_toks, eva_locs, {})

    vulg_toks = [
        rng.choice(["in", "principio", "creavit", "deus", "caelum", "terram", "et", "erat"])
        for _ in range(1200)
    ]
    vulg_locs = [f"latVUC_GEN_{(i // 100) + 1:02d}_read.txt:line:{(i // 10) + 1}" for i in range(1200)]
    vulg_synth = pfg.PreparedCorpus(vulg_toks, vulg_locs, {})

    corpora = {"eva": eva_synth, "vulgate": vulg_synth}

    # 1. Varredura de l_min sobre ensemble pré-calculado
    c_sum, c_arr = pfg.evaluate_corpora_ensemble(
        corpora, mode="uniform", num_tables=4, base_seed=2007, num_lags=40, fit_min_lags=(200, 500)
    )
    df_lmin = pfg.evaluate_lmin_sweep(c_sum, c_arr, lmin_grid=(10, 50, 200, 500))
    assert set(df_lmin["corpus"]) == {"eva", "vulgate"}
    assert set(df_lmin["l_min"]) == {10, 50, 200, 500}

    # 2. Sensibilidade a l_max
    df_lmax = pfg.evaluate_lmax_sensitivity(
        corpora, divisors=(20, 10, 5), min_lag=200, num_tables=3, num_lags=35, workers=2
    )
    assert set(df_lmax["l_max_regra"]) == {"N/20", "N/10", "N/5"}
    assert "delta_vs_N10" in df_lmax.columns

    # 3. Embaralhamento estrutural preservando N exatamente constante
    df_shuf = pfg.evaluate_structural_shuffling(
        corpora,
        num_tables=3,
        num_lags=35,
        fit_min_lags=(200,),
        include_dfa1=True,
        dfa_num_lags=20,
        workers=2,
    )
    assert set(df_shuf["metodo"]) == {"F(l)", "DFA-1"}
    for cid, grp in df_shuf.groupby("corpus"):
        assert grp["walk_length"].nunique() == 1, f"Comprimento N mudou em {cid}"

    # 4. Estimadores alternativos (OLS, WLS, Dois regimes, DFA-1)
    # Usa corpus ligeiramente maior para ter pontos acima de l_min=2000.
    big_eva = pfg.PreparedCorpus(eva_toks * 6, eva_locs * 6, {})
    df_est = pfg.evaluate_alpha_estimators(
        {"eva": big_eva},
        num_tables=3,
        num_lags=40,
        dfa_num_lags=25,
        include_two_regime=True,
        workers=2,
    )
    assert {"ols_2k", "ols_5k", "wls_2k", "two_regime", "dfa1_2k", "dfa1_100"}.issubset(
        set(df_est["estimador"])
    )

    # 5. Sensibilidade a espaços
    df_sp = pfg.evaluate_spaces_sensitivity(
        {"eva": big_eva}, num_tables=3, num_lags=35, min_lag=2000, workers=2
    )
    assert set(df_sp["incluir_espacos"]) == {False, True}

    # 6. Todos os novos gráficos retornam Figure e gravam PNG não vazio
    df_grid = pfg.evaluate_lag_grid_sensitivity(
        {"eva": big_eva}, num_lags_grid=(25, 100), include_linear=True, linear_points=60
    )
    figs = [
        pfg.plots.plot_lag_grid_convergence(df_grid, save_path=tmp_path / "lag_grid.png"),
        pfg.plots.plot_lmin_sweep(df_lmin, save_path=tmp_path / "lmin.png"),
        pfg.plots.plot_lmax_sensitivity(df_lmax, save_path=tmp_path / "lmax.png"),
        pfg.plots.plot_structural_shuffling(df_shuf, min_lag=200, metodo="F(l)", save_path=tmp_path / "shuf.png"),
        pfg.plots.plot_estimator_comparison(df_est, include_two_regime=True, save_path=tmp_path / "est.png"),
    ]
    for fig in figs:
        assert isinstance(fig, Figure)
        plt.close(fig)
    for png in ("lag_grid.png", "lmin.png", "lmax.png", "shuf.png", "est.png"):
        assert (tmp_path / png).stat().st_size > 0


def test_autocorrelation_ensemble_and_folio_shuffle_repetition(tmp_path: Path) -> None:
    eva_toks = ["qokedy", "daiin", "chedy", "shedy", "qokaiin", "okal"] * 80
    eva_locs = [f"<f{(i // 20) + 1}r.P1.{(i // 5) + 1};A>" for i in range(len(eva_toks))]
    eva_synth = pfg.PreparedCorpus(eva_toks, eva_locs, {})

    ac_ens = pfg.evaluate_autocorrelation_ensemble(
        {"eva": eva_synth},
        mode="uniform",
        num_tables=4,
        base_seed=2007,
        max_lag=200,
        smooth_window=20,
        workers=2,
    )
    assert "eva" in ac_ens
    assert ac_ens["eva"]["Cc_median"].shape == ac_ens["eva"]["x"].shape
    fig_ac_ens = pfg.plots.plot_autocorrelation_ensemble(
        ac_ens, save_path=tmp_path / "ac_ens.png"
    )
    assert isinstance(fig_ac_ens, Figure)
    plt.close(fig_ac_ens)
    assert (tmp_path / "ac_ens.png").stat().st_size > 0

    shuf = pfg.shuffle_corpus_folios(eva_synth, seed=2007)
    assert shuf.token_count == eva_synth.token_count
    assert sorted(shuf.tokens) == sorted(eva_synth.tokens)
    assert shuf.metadata["folio_shuffled"] is True

    t3_orig = pfg.analyze_eva_table3_conditions(eva_synth, max_gap=30, include_scrambled=False)
    t3_shuf = pfg.analyze_eva_table3_conditions(shuf, max_gap=30, include_scrambled=False)
    df_cmp = pfg.compare_table3_folio_shuffling(t3_orig, t3_shuf)
    assert "xC_original" in df_cmp.columns
    assert "xC_folios_embaralhados" in df_cmp.columns
    assert len(df_cmp) == 5

    # Testa bateria formal de equivalência (KS, Mann-Whitney, Wasserstein, TOST)
    s_a, a_a = pfg.evaluate_corpora_ensemble(
        {"eva": eva_synth}, mode="uniform", num_tables=6, num_lags=20, fit_min_lags=(20,)
    )
    s_b, a_b = pfg.evaluate_corpora_ensemble(
        {"eva": eva_synth}, mode="frequency_rank", num_tables=6, num_lags=20, fit_min_lags=(20,)
    )
    df_eq = pfg.evaluate_table_mode_equivalence(s_a, a_a, s_b, a_b, fit_min_lags=(20,))
    assert len(df_eq) == 1
    assert {"ks_D", "ks_p", "mw_p", "wasserstein_1", "tost_p", "equivalente_tost_005"}.issubset(
        df_eq.columns
    )

    # Testa truncamento, comparação de ensembles truncados e gráfico
    eva_trunc = pfg.truncate_corpus(eva_synth, max_tokens=200, start_token=10)
    assert eva_trunc.token_count == 200
    assert eva_trunc.locations[0] == eva_synth.locations[10]
    s_t, a_t = pfg.evaluate_corpora_ensemble(
        {"eva": eva_trunc}, mode="frequency_rank", num_tables=6, num_lags=20, fit_min_lags=(20,)
    )
    df_tr = pfg.compare_truncated_ensembles(
        s_b, s_t, trunc_arrays=a_t, fit_min_lag=20, common_max_lag=200
    )
    assert len(df_tr) == 1
    assert {"alpha_orig_med", "alpha_trunc_med", "alpha_comum_med", "delta_mediana"}.issubset(
        df_tr.columns
    )
    fig_tr = pfg.plots.plot_truncation_comparison(
        df_tr, s_t, a_t, fit_key="20", token_limit=200, save_path=tmp_path / "trunc.png"
    )
    assert isinstance(fig_tr, Figure)
    plt.close(fig_tr)
    assert (tmp_path / "trunc.png").stat().st_size > 0

    sim_map = {
        "eva_recipes": pfg.analyze_similar_token_repetition(eva_synth, max_gap=20, fit=False),
        "idra_rabba": pfg.analyze_similar_token_repetition(eva_synth, max_gap=20, fit=False),
    }
    fig_ri = pfg.plots.plot_recipes_vs_idra(
        {"eva_recipes": s_b["eva"], "idra_rabba": s_b["eva"]},
        {"eva_recipes": a_b["eva"], "idra_rabba": a_b["eva"]},
        sim_map,
        fit_key="20",
        max_gap=20,
        save_path=tmp_path / "recipes_idra.png",
    )
    assert isinstance(fig_ri, Figure)
    plt.close(fig_ri)
    assert (tmp_path / "recipes_idra.png").stat().st_size > 0
