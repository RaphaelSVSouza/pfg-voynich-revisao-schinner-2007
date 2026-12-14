"""Testes dos controles de embaralhamento com blocos de mesmo tamanho e intra-unidade."""

from __future__ import annotations

import numpy as np

import pfg


def _synthetic_eva(n_tokens: int = 1200) -> pfg.PreparedCorpus:
    vocab_a = ["daiin", "qokedy", "chedy", "okal", "shol", "chol"]
    vocab_b = ["otaiin", "shedy", "qokaiin", "dar", "dal", "ar"]
    half = n_tokens // 2
    toks = [vocab_a[i % len(vocab_a)] for i in range(half)] + [
        vocab_b[i % len(vocab_b)] for i in range(n_tokens - half)
    ]
    locs = [f"<f{(i // 50) + 1}r.P1.{(i // 10) + 1};A>" for i in range(n_tokens)]
    return pfg.PreparedCorpus(toks, locs, {})


def _synthetic_vulgate(n_tokens: int = 1200) -> pfg.PreparedCorpus:
    rng = np.random.default_rng(2007)
    words = ["in", "principio", "creavit", "deus", "caelum", "terram", "et", "erat"]
    toks = [str(rng.choice(words)) for _ in range(n_tokens)]
    locs = [f"latVUC_GEN_{(i // 100) + 1:02d}_read.txt:line:{(i // 10) + 1}" for i in range(n_tokens)]
    return pfg.PreparedCorpus(toks, locs, {})


def test_fixed_symbol_blocks_cover_corpus_and_respect_target() -> None:
    corpus = _synthetic_eva()
    lengths = pfg.fixed_symbol_block_lengths(corpus, 100)
    assert sum(lengths) == corpus.symbol_count
    assert all(length >= 100 for length in lengths[:-1])


def test_matched_block_shuffling_preserves_n_and_pairs_by_seed() -> None:
    corpora = {"eva": _synthetic_eva(), "vulgate": _synthetic_vulgate()}
    summary, samples = pfg.evaluate_matched_block_shuffling(
        corpora,
        block_bits=(500, 2000),
        num_tables=4,
        num_lags=35,
        fit_min_lags=(200,),
        return_samples=True,
    )
    assert set(summary["variante"]) == {
        "original",
        "unidades_naturais",
        "blocos_500_bits",
        "blocos_2000_bits",
    }
    for cid, grp in summary.groupby("corpus"):
        assert grp["walk_length"].nunique() == 1, f"Comprimento N mudou em {cid}"
        assert grp.loc[grp["variante"] == "original", "delta_vs_original"].iloc[0] == 0.0
    # Blocos menores => mais blocos.
    eva = summary[summary["corpus"] == "eva"].set_index("variante")
    assert eva.loc["blocos_500_bits", "n_blocos"] > eva.loc["blocos_2000_bits", "n_blocos"]
    assert set(samples["seed"]) == {2007, 2008, 2009, 2010}

    pairs = pfg.compare_shuffled_pairs(samples, voynich=("eva",))
    assert set(pairs["controle"]) == {"vulgate"}
    assert pairs["p_voynich_maior"].between(0.0, 1.0).all()
    assert (pairs["N_pares"] == 4).all()


def test_within_unit_shuffling_separates_sequential_from_local_concentration() -> None:
    # Processo com atração sequencial pura: metade das vezes repete o token anterior.
    rng = np.random.default_rng(7)
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]
    toks: list[str] = [words[0]]
    for _ in range(1199):
        toks.append(toks[-1] if rng.random() < 0.5 else str(rng.choice(words)))
    locs = [f"<f{(i // 100) + 1}r.P1.{(i // 20) + 1};A>" for i in range(len(toks))]
    corpus = pfg.PreparedCorpus(toks, locs, {})

    df = pfg.evaluate_within_unit_token_shuffling(
        {"synth": corpus}, units=("line", "natural", "global"), num_shuffles=9
    )
    rows = df.set_index("unidade")
    assert rows.loc["original", "razao_P0_P1_media"] > 2
    for unit in ("line", "natural", "global"):
        # Embaralhar dentro da unidade destrói a atração adjacente.
        assert rows.loc[unit, "razao_P0_P1_media"] < rows.loc["original", "razao_P0_P1_media"]
        assert rows.loc[unit, "p_perm_razao_original_maior"] == 0.1
    assert rows.loc["line", "n_unidades"] == len(toks) // 20
    assert rows.loc["global", "n_unidades"] == 1


def test_new_shuffling_plots_return_figures(tmp_path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    corpora = {"eva": _synthetic_eva(), "vulgate": _synthetic_vulgate()}
    df_blocks = pfg.evaluate_matched_block_shuffling(
        corpora, block_bits=(500,), num_tables=3, num_lags=35, fit_min_lags=(200,)
    )
    df_units = pfg.evaluate_within_unit_token_shuffling(corpora, num_shuffles=3)
    figs = [
        pfg.plots.plot_matched_block_shuffling(df_blocks, min_lag=200, save_path=tmp_path / "blocks.png"),
        pfg.plots.plot_within_unit_token_shuffling(df_units, save_path=tmp_path / "units.png"),
    ]
    for fig in figs:
        assert isinstance(fig, Figure)
        plt.close(fig)
    assert (tmp_path / "blocks.png").stat().st_size > 0
    assert (tmp_path / "units.png").stat().st_size > 0
