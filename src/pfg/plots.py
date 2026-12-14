"""Funções modulares de visualização para Schinner (2007), orientadas a Notebook.

Todas as funções recebem resultados já calculados em memória, constroem e
retornam um objeto ``matplotlib.figure.Figure`` sem fechar a figura nem forçar
backend global. Se ``save_path`` for informado, exportam o arquivo em disco.
"""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

from pfg.autocorrelation import adjacent_average, analyze_autocorrelation
from pfg.preprocessing import PreparedCorpus
from pfg.references import (
    CORPUS_COLORS,
    CORPUS_LABELS,
    FIGURE3_SIMILAR_FIT,
    MODE_LABELS,
    SECTION_LABELS,
    TABLE2_SECTIONS,
    TABLE3_SELECTED,
)
from pfg.token_repetition import eq12_model, eq13_model
from pfg.validation import compare_ensemble_with_schinner


def _positive_integer(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool) and int(value) > 0


def _maybe_save(fig: Figure, save_path: str | Path | None, *, dpi: int = 160) -> Figure:
    if save_path is not None:
        target = Path(save_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=dpi, bbox_inches="tight")
    return fig


def _corpus_linestyle(cid: str) -> str:
    if cid in {"v101", "v101_native"}:
        return "--"
    if cid == "v101_eva":
        return "-."
    return "-"


def plot_fluctuation_curves(
    walk_analyses: Mapping[str, dict],
    *,
    show_table2_asymptote: bool = True,
    title: str | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Plota curvas F(l) e F(l)/F_IID(l) para uma única tabela de codificação (estilo Figura 1)."""
    if not walk_analyses:
        raise ValueError("Forneça ao menos uma análise de caminhada para plotar")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)
    max_lag_overall = 1

    for cid, analysis in walk_analyses.items():
        curve = analysis["curve"]
        lags = np.asarray([p["lag"] for p in curve], dtype=np.float64)
        fluct = np.asarray([p["fluctuation"] for p in curve], dtype=np.float64)
        max_lag_overall = max(max_lag_overall, int(lags[-1]))

        color = CORPUS_COLORS.get(cid, "#333333")
        label = CORPUS_LABELS.get(cid, cid)
        if analysis.get("fit") is not None:
            label = f"{label} (α={analysis['fit']['exponent']:.3f})"
        ls = _corpus_linestyle(cid)

        p_one = analysis["one_fraction"]
        iid = np.sqrt(max(4.0 * p_one * (1.0 - p_one), 1e-12) * lags)

        axes[0].loglog(lags, fluct, color=color, ls=ls, lw=1.8, label=label)
        axes[1].semilogx(lags, fluct / iid, color=color, ls=ls, lw=1.8, label=CORPUS_LABELS.get(cid, cid))

    x_ref = np.geomspace(1, max_lag_overall, 200)
    axes[0].loglog(x_ref, np.sqrt(x_ref), ls=":", color="#555555", lw=1.2, label="Referência √l (α=0,5)")
    if show_table2_asymptote:
        x_asym = x_ref[x_ref >= 2000]
        if len(x_asym):
            ref = TABLE2_SECTIONS["all"]
            axes[0].loglog(
                x_asym,
                ref["amplitude"] * (x_asym ** ref["exponent"]),
                ls="-.",
                color="#8B0000",
                lw=1.3,
                label=f"Assíntota Tabela 2 ({ref['amplitude']}·l^{ref['exponent']})",
            )
    axes[1].axhline(1.0, ls=":", color="#555555", lw=1.2, label="Bits IID (razão = 1)")

    axes[0].set(title="Flutuação F(l) em escala log-log", xlabel="Escala l (bits)", ylabel="F(l)")
    axes[1].set(
        title="Razão F(l) / √(4p(1−p)l) frente a bits IID",
        xlabel="Escala l (bits)",
        ylabel="F(l) / F_IID(l)",
    )
    for ax in axes:
        ax.grid(True, which="both", alpha=0.20)
        ax.legend(fontsize=8.5, loc="upper left")

    fig.suptitle(title or "Caminhada aleatória de Schinner (2007) — tabela única de 5 bits", fontsize=11.5)
    return _maybe_save(fig, save_path)


def plot_fluctuation_ensemble(
    corpus_summaries: Mapping[str, dict],
    corpus_arrays: Mapping[str, Mapping[str, np.ndarray]],
    *,
    fit_key: str = "2000",
    save_path: str | Path | None = None,
) -> Figure:
    """Figura 1 com mediana e faixas de dispersão (IQR 25–75% e empírica 95% [p2,5–p97,5])."""
    if not corpus_arrays:
        raise ValueError("Forneça resultados não vazios do ensemble para plotar")

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.6), constrained_layout=True)
    max_lag_overall = 1

    for cid, arrays in corpus_arrays.items():
        lags = arrays["lags"]
        max_lag_overall = max(max_lag_overall, int(lags[-1]))
        color = CORPUS_COLORS.get(cid, "#333333")
        label = CORPUS_LABELS.get(cid, cid)
        alpha_info = corpus_summaries[cid]["alpha_summary"].get(fit_key)
        legend_label = (
            f"{label} (α={alpha_info['median']:.2f} [{alpha_info['p025']:.2f}–{alpha_info['p975']:.2f}])"
            if alpha_info
            else label
        )
        ls = _corpus_linestyle(cid)

        axes[0].fill_between(lags, arrays["F_p025"], arrays["F_p975"], color=color, alpha=0.10)
        axes[0].fill_between(lags, arrays["F_p25"], arrays["F_p75"], color=color, alpha=0.22)
        axes[0].loglog(lags, arrays["F_median"], color=color, ls=ls, lw=1.8, label=legend_label)

        axes[1].fill_between(lags, arrays["F_norm_p025"], arrays["F_norm_p975"], color=color, alpha=0.10)
        axes[1].fill_between(lags, arrays["F_norm_p25"], arrays["F_norm_p75"], color=color, alpha=0.22)
        axes[1].semilogx(lags, arrays["F_norm_median"], color=color, ls=ls, lw=1.8, label=label)

    x_ref = np.geomspace(1, max_lag_overall, 200)
    axes[0].loglog(x_ref, np.sqrt(x_ref), ls=":", color="#555555", lw=1.2, label="Referência √l (α=0,5)")
    x_asym = x_ref[x_ref >= 2000]
    if len(x_asym):
        ref = TABLE2_SECTIONS["all"]
        axes[0].loglog(
            x_asym,
            ref["amplitude"] * (x_asym ** ref["exponent"]),
            ls="-.",
            color="#8B0000",
            lw=1.3,
            label=f"Assíntota Tabela 2 ({ref['amplitude']}·l^{ref['exponent']})",
        )
    axes[1].axhline(1.0, ls=":", color="#555555", lw=1.2, label="Bits IID (razão = 1)")

    first_summary = next(iter(corpus_summaries.values()))
    mode = first_summary["mode"]
    n_tables = first_summary["parameters"]["num_tables"]
    n_lags = first_summary["parameters"]["num_lags"]

    axes[0].set(
        title="Flutuação F(l) — mediana e dispersão entre tabelas sorteadas",
        xlabel="Escala l (bits)",
        ylabel="F(l)",
    )
    axes[1].set(
        title="Razão F(l) / √(4p(1−p)l) — desvio em relação a bits IID",
        xlabel="Escala l (bits)",
        ylabel="F(l) / F_IID(l)",
    )
    for ax in axes:
        ax.grid(True, which="both", alpha=0.20)
        ax.legend(fontsize=8.0, loc="upper left")

    fig.suptitle(
        f"{MODE_LABELS.get(mode, mode)}\n"
        f"{n_tables} tabelas com seed reprodutível | ~{n_lags} lags exatos até N/10 | "
        f"faixas: IQR (25–75%) e empírica 95% (2,5–97,5%) | legenda: α({fit_key}–N/10)",
        fontsize=11.0,
    )
    return _maybe_save(fig, save_path)


def plot_corpus_dispersion_grid(
    corpus_summaries: Mapping[str, dict],
    corpus_arrays: Mapping[str, Mapping[str, np.ndarray]],
    *,
    save_path: str | Path | None = None,
) -> Figure:
    """Grade individual por corpus mostrando curvas individuais translúcidas e faixas de dispersão."""
    if not corpus_arrays:
        raise ValueError("Forneça resultados não vazios do ensemble para plotar")

    cids = list(corpus_arrays)
    ncols = min(3, len(cids))
    nrows = (len(cids) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 4.4 * nrows), constrained_layout=True)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, cid in zip(axes_flat, cids):
        arrays = corpus_arrays[cid]
        summary = corpus_summaries[cid]
        lags = arrays["lags"]
        color = CORPUS_COLORS.get(cid, "#333333")

        stride = max(1, len(arrays["F_trials"]) // 60)
        for row in arrays["F_trials"][::stride]:
            ax.loglog(lags, row, color=color, alpha=0.06, lw=0.6)

        ax.fill_between(lags, arrays["F_p025"], arrays["F_p975"], color=color, alpha=0.16, label="Faixa 95% (2,5–97,5%)")
        ax.fill_between(lags, arrays["F_p25"], arrays["F_p75"], color=color, alpha=0.30, label="IQR 25–75%")
        ax.loglog(lags, arrays["F_median"], color="black", lw=1.8, label="Mediana")
        ax.loglog(lags, np.sqrt(lags), ls=":", color="#555555", lw=1.1, label="√l")
        if cid == "eva" or cid.startswith("v101"):
            mask = lags >= 2000
            if np.any(mask):
                ref = TABLE2_SECTIONS["all"]
                ax.loglog(
                    lags[mask],
                    ref["amplitude"] * (lags[mask] ** ref["exponent"]),
                    ls="--",
                    color="#8B0000",
                    lw=1.2,
                    label="Tabela 2 (EVA)",
                )

        a2k = summary["alpha_summary"].get("2000")
        a5k = summary["alpha_summary"].get("5000")
        subtitle = CORPUS_LABELS.get(cid, cid)
        if a2k and a5k:
            subtitle += (
                f"\nα(2k): {a2k['median']:.3f} [{a2k['p025']:.3f}–{a2k['p975']:.3f}] | "
                f"α(5k): {a5k['median']:.3f} [{a5k['p025']:.3f}–{a5k['p975']:.3f}]"
            )
        ax.set_title(subtitle, fontsize=9.5)
        ax.set_xlabel("Escala l (bits)")
        ax.set_ylabel("F(l)")
        ax.grid(True, which="both", alpha=0.20)
        ax.legend(fontsize=7.5, loc="upper left")

    for ax in axes_flat[len(cids) :]:
        ax.set_visible(False)

    first_summary = next(iter(corpus_summaries.values()))
    mode = first_summary["mode"]
    fig.suptitle(
        f"Dispersão por corpus — {MODE_LABELS.get(mode, mode)}\n"
        f"{first_summary['parameters']['num_tables']} tabelas aleatórias | faixas 95%, IQR e mediana",
        fontsize=11.0,
    )
    return _maybe_save(fig, save_path)


def plot_table2_sections_ensemble(
    section_summaries: Mapping[str, dict],
    section_arrays: Mapping[str, Mapping[str, np.ndarray]],
    *,
    schinner_comparison: Mapping[str, dict] | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Grade 2×3 das 6 seções da Tabela 2 com faixa empírica 95% e assíntota publicada."""
    if not section_arrays:
        raise ValueError("Forneça resultados das seções EVA para plotar")

    comparison = (
        schinner_comparison
        if schinner_comparison is not None
        else compare_ensemble_with_schinner({}, {}, section_summaries, section_arrays)
    )
    sec_names = list(section_arrays)
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.0), constrained_layout=True)

    for ax, sec_name in zip(axes.flat, sec_names):
        arrays = section_arrays[sec_name]
        summary = section_summaries[sec_name]
        ref = TABLE2_SECTIONS[sec_name]
        lags = arrays["lags"]
        adaptive_min = summary["adaptive_lag_min"]

        stride = max(1, len(arrays["F_trials"]) // 60)
        for row in arrays["F_trials"][::stride]:
            ax.loglog(lags, row, color="#D55E00", alpha=0.05, lw=0.6)

        ax.fill_between(lags, arrays["F_p025"], arrays["F_p975"], color="#D55E00", alpha=0.18, label="Faixa 95% (2,5–97,5%)")
        ax.fill_between(lags, arrays["F_p25"], arrays["F_p75"], color="#D55E00", alpha=0.34, label="IQR 25–75%")
        ax.loglog(lags, arrays["F_median"], color="black", lw=1.8, label="Mediana")
        ax.loglog(lags, np.sqrt(lags), ls=":", color="#555555", lw=1.1, label="√l")

        mask = lags >= adaptive_min
        ax.loglog(
            lags[mask],
            ref["amplitude"] * (lags[mask] ** ref["exponent"]),
            ls="--",
            color="#8B0000",
            lw=1.7,
            label=f"Tabela 2 (a={ref['amplitude']}, α={ref['exponent']})",
        )

        comp = comparison["eva_sections_table2"][sec_name]["ranges"]["adaptive"]
        a_info = comp["alpha"]
        status = "DENTRO" if a_info["in_empirical_95"] else "FORA"
        ax.set_title(
            f"{SECTION_LABELS[sec_name]}\n"
            f"α: med={a_info['stats']['median']:.3f} [{a_info['stats']['p025']:.3f}–{a_info['stats']['p975']:.3f}] | "
            f"Schinner={ref['exponent']:.3f} ({status}, p{a_info['empirical_percentile']:.0f})",
            fontsize=9.2,
        )
        ax.set_xlabel("Escala l (bits)")
        ax.set_ylabel("F(l)")
        ax.grid(True, which="both", alpha=0.20)
        ax.legend(fontsize=7.3, loc="upper left")

    first = next(iter(section_summaries.values()))
    n_tables = first["parameters"]["num_tables"]
    mode = first["mode"]
    fig.suptitle(
        f"Seções da Tabela 2 de Schinner (2007) — {n_tables} tabelas aleatórias ({mode})\n"
        "Comparação da assíntota e do expoente α publicados contra a faixa empírica 95% em [max(2000, 3·lco), N/10]",
        fontsize=11.5,
    )
    return _maybe_save(fig, save_path)


def plot_validation_forest(
    corpus_summaries: Mapping[str, dict],
    corpus_arrays: Mapping[str, Mapping[str, np.ndarray]],
    section_summaries: Mapping[str, dict] | None = None,
    section_arrays: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    *,
    save_path: str | Path | None = None,
) -> Figure:
    """Forest plot comparando valores de Schinner contra faixa 95%, IQR e IC 95% das tabelas."""
    comparison = compare_ensemble_with_schinner(
        corpus_summaries, corpus_arrays, section_summaries, section_arrays
    )
    rows: list[tuple[str, dict, str]] = []

    for sec_name in TABLE2_SECTIONS:
        if sec_name not in comparison["eva_sections_table2"]:
            continue
        item = comparison["eva_sections_table2"][sec_name]
        rows.append((item["label"], item["ranges"]["adaptive"]["alpha"], "#D55E00"))

    for ext_name, item in comparison.get("extensions", {}).items():
        if "2000" in item["ranges"]:
            color = CORPUS_COLORS.get(ext_name, "#222222")
            rows.append((f"{item['label']} (vs. α EVA)", item["ranges"]["2000"], color))

    for cname in ("vulgate", "luther", "alice", "chinese", "idra_rabba"):
        if cname not in comparison["controls_vs_05"]:
            continue
        item = comparison["controls_vs_05"][cname]
        if "2000" in item["ranges"]:
            rows.append((f"{item['label']} [2k–N/10]", item["ranges"]["2000"], "#0072B2"))
        if "5000" in item["ranges"]:
            rows.append((f"{item['label']} [5k–N/10]", item["ranges"]["5000"], "#009E73"))

    if not rows:
        raise ValueError("Nenhuma comparação disponível para o forest plot")

    fig, ax = plt.subplots(figsize=(11.5, 0.55 * len(rows) + 2.2), constrained_layout=True)
    y_pos = np.arange(len(rows))[::-1]

    for y, (label, check, color) in zip(y_pos, rows):
        stats = check["stats"]
        ax.plot([stats["p025"], stats["p975"]], [y, y], color=color, lw=2.2, alpha=0.55, solid_capstyle="round")
        ax.plot([stats["p25"], stats["p75"]], [y, y], color=color, lw=6.5, alpha=0.60, solid_capstyle="butt")
        ci_low = stats.get("median_ci95_low", stats["mean_ci95_low"])
        ci_high = stats.get("median_ci95_high", stats["mean_ci95_high"])
        ax.plot([ci_low, ci_high], [y, y], color="black", lw=2.6)
        ax.scatter([stats["median"]], [y], color="black", s=28, zorder=4)

        marker_color = "#1B7837" if check["in_empirical_95"] else "#B2182B"
        ax.scatter(
            [check["published"]],
            [y],
            marker="*",
            s=155,
            color=marker_color,
            edgecolors="black",
            linewidths=0.6,
            zorder=5,
        )
        tag = f"p{check['empirical_percentile']:.1f}" + (" ✓" if check["in_empirical_95"] else " ✗")
        ax.text(
            max(stats["p975"], check["published"]) + 0.012,
            y,
            tag,
            va="center",
            ha="left",
            fontsize=8.3,
            color=marker_color,
            fontweight="bold",
        )

    ax.axvline(0.5, ls=":", color="#555555", lw=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.set_xlabel("Expoente α")
    ax.set_xlim(0.35, 1.02)
    ax.grid(True, axis="x", alpha=0.25)

    handles = [
        Line2D([0], [0], color="#666666", lw=2.2, alpha=0.6, label="Faixa empírica 95% das tabelas [p2,5–p97,5]"),
        Line2D([0], [0], color="#666666", lw=6.5, alpha=0.6, label="IQR das tabelas [p25–p75]"),
        Line2D([0], [0], color="black", lw=2.6, marker="o", markersize=5, label="Mediana + IC 95% bootstrap da mediana"),
        Line2D([0], [0], color="none", marker="*", markersize=11, markerfacecolor="#1B7837", markeredgecolor="black", label="Referência DENTRO da faixa 95%"),
        Line2D([0], [0], color="none", marker="*", markersize=11, markerfacecolor="#B2182B", markeredgecolor="black", label="Referência FORA da faixa 95%"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8.2, framealpha=0.92)

    ref_summary = (
        next(iter(corpus_summaries.values()))
        if corpus_summaries
        else next(iter((section_summaries or {}).values()))
    )
    num_tables = ref_summary["parameters"]["num_tables"]
    mode = ref_summary["mode"]
    ax.set_title(
        f"Schinner (2007) vs. dispersão de {num_tables} tabelas aleatórias ({mode})\n"
        "Estrela = valor publicado (Tabela 2) ou referência qualitativa α=0,5 (controles) | pXX = percentil empírico",
        fontsize=11.0,
    )
    return _maybe_save(fig, save_path)


def plot_alpha_distributions(
    summaries_or_modes: Mapping[str, dict],
    *,
    fit_min_lag: int = 2000,
    save_path: str | Path | None = None,
) -> Figure:
    """Boxplots + jitter dos expoentes α entre corpora (aceita um modo único ou dict de modos)."""
    if not summaries_or_modes:
        raise ValueError("Forneça sumários de ensemble não vazios")

    first_val = next(iter(summaries_or_modes.values()))
    if "trials" in first_val:
        results_by_mode: Mapping[str, Mapping[str, dict]] = {first_val["mode"]: summaries_or_modes}
    else:
        results_by_mode = summaries_or_modes

    key = str(fit_min_lag)
    modes = list(results_by_mode)
    cids = list(next(iter(results_by_mode.values())))

    fig, axes = plt.subplots(
        1,
        len(modes),
        figsize=(7.2 * len(modes), 5.2),
        sharey=True,
        constrained_layout=True,
    )
    axes_arr = np.atleast_1d(axes)

    for ax, mode in zip(axes_arr, modes):
        positions = np.arange(len(cids))
        data = [
            [
                t["fits"][key]["exponent"]
                for t in results_by_mode[mode][cid]["trials"]
                if key in t["fits"]
            ]
            for cid in cids
        ]
        bp = ax.boxplot(
            data,
            positions=positions,
            widths=0.5,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "black", "linewidth": 1.8},
        )
        rng = np.random.default_rng(2007)
        for idx, (patch, values, cid) in enumerate(zip(bp["boxes"], data, cids)):
            color = CORPUS_COLORS.get(cid, "#555555")
            patch.set_facecolor(color)
            patch.set_alpha(0.32)
            jitter = rng.uniform(-0.15, 0.15, size=len(values))
            ax.scatter(
                np.full(len(values), idx) + jitter,
                values,
                color=color,
                alpha=0.55,
                s=16,
                edgecolors="none",
            )
        ax.axhline(0.5, ls=":", color="#555555", lw=1.2, label="α = 0,5 (referência)")
        ax.axhline(
            TABLE2_SECTIONS["all"]["exponent"],
            ls="--",
            color="#8B0000",
            lw=1.2,
            label=f"α = {TABLE2_SECTIONS['all']['exponent']} (EVA Tabela 2)",
        )
        ax.set_xticks(positions)
        ax.set_xticklabels([CORPUS_LABELS.get(c, c) for c in cids], rotation=20, ha="right")
        ax.set_title(MODE_LABELS.get(mode, mode), fontsize=10.0)
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=8.0, loc="lower left")

    axes_arr[0].set_ylabel(f"Expoente α ajustado em [{fit_min_lag:,} – N/10]".replace(",", "."))
    fig.suptitle(
        f"Distribuição dos expoentes α entre tabelas sorteadas com seed (ajuste {fit_min_lag}–N/10)",
        fontsize=11.5,
    )
    return _maybe_save(fig, save_path)


def plot_autocorrelation(
    analyses: Mapping[str, dict],
    *,
    smooth_window: int = 100,
    zoom: tuple[int, int] = (1000, 1030),
    save_path: str | Path | None = None,
) -> Figure:
    """Reproduz a Figura 2 de Schinner (2007): Cc(l) suavizada por 100 pontos e detalhe de C(l)."""
    if (
        not analyses
        or len(zoom) != 2
        or not all(_positive_integer(v) for v in zoom)
        or zoom[0] > zoom[1]
    ):
        raise ValueError("Selecione análises válidas e um intervalo de zoom positivo e crescente")

    fallback_colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#E69F00"]
    styles = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), constrained_layout=True)

    for index, (cid, result) in enumerate(analyses.items()):
        points = result["curve"][1:]
        lags = np.asarray([p["lag"] for p in points])
        cumulative = [p["cumulative_autocorrelation"] for p in points]
        x, y = adjacent_average(cumulative, window=smooth_window)
        label = CORPUS_LABELS.get(cid, cid)
        if not len(x):
            x, y = lags, cumulative
            label += " (sem suavização: trecho curto)"

        color = CORPUS_COLORS.get(cid, fallback_colors[index % len(fallback_colors)])
        style = styles[index % len(styles)]
        axes[0].semilogx(x, y, color=color, linestyle=style, linewidth=1.5, label=label)

        mask = (lags >= zoom[0]) & (lags <= zoom[1])
        zoom_label = CORPUS_LABELS.get(cid, cid)
        if not mask.any():
            mask = np.ones(len(lags), dtype=bool)
            zoom_label += " (lags disponíveis)"
        raw = np.asarray([p["autocorrelation"] for p in points])
        axes[1].plot(
            lags[mask],
            raw[mask],
            color=color,
            linestyle=style,
            marker="o",
            markersize=3,
            linewidth=1.2,
            label=zoom_label,
        )

    axes[0].set(
        title=f"Cumulativa Cc(l): média adjacente de {smooth_window} pontos",
        xlabel="Lag l (bits)",
        ylabel="Cc(l), sem normalização",
    )
    axes[1].set(
        title=f"C(l) bruto: detalhe em {zoom[0]}–{zoom[1]}",
        xlabel="Lag l (bits)",
        ylabel="C(l), sem normalização",
    )
    for ax in axes:
        ax.axhline(0, color="#666666", linewidth=0.7)
        ax.grid(True, alpha=0.20)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8.5)
    return _maybe_save(fig, save_path)


def plot_autocorrelation_mean_policies(
    corpus: PreparedCorpus,
    *,
    corpus_id: str = "eva",
    strategy: str = "fixed",
    mapping: Mapping[str, str] | None = None,
    allow_shared_tail: bool = False,
    max_lag: int = 30_000,
    smooth_window: int = 100,
    save_path: str | Path | None = None,
) -> Figure:
    """Compara a cauda de Cc(l) entre as políticas de média 'valid_starts' e 'global' na Eq. (4)."""
    fig, ax = plt.subplots(figsize=(10.0, 4.8), constrained_layout=True)
    color = CORPUS_COLORS.get(corpus_id, "#D55E00")
    label_base = CORPUS_LABELS.get(corpus_id, corpus_id)

    for policy, style in [("valid_starts", "-"), ("global", "--")]:
        res = analyze_autocorrelation(
            corpus,
            strategy=strategy,
            mapping=mapping,
            allow_shared_tail=allow_shared_tail,
            max_lag=max_lag,
            mean_policy=policy,
        )
        cc = [p["cumulative_autocorrelation"] for p in res["curve"][1:]]
        x, y = adjacent_average(cc, window=min(smooth_window, len(cc)))
        if not len(x):
            x = np.arange(1, len(cc) + 1)
            y = np.asarray(cc)
        ax.semilogx(x, y, color=color, ls=style, lw=1.7, label=f"{label_base} — média {policy}")

    ax.axhline(0, color="#666666", lw=0.7)
    ax.set(
        title=f"{label_base}: sensibilidade de Cc(l) à convenção finita da média na Eq. (4)",
        xlabel="Lag l (bits)",
        ylabel="Cc(l), suavizada",
    )
    ax.grid(True, alpha=0.20)
    ax.legend(fontsize=9.0)
    return _maybe_save(fig, save_path)


def plot_autocorrelation_ensemble(
    ensemble_results: Mapping[str, dict],
    *,
    fixed_analyses: Mapping[str, dict] | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Plota Cc(l) suavizada (Figura 2) com mediana, IQR e faixa empírica 95% entre tabelas."""
    if not ensemble_results:
        raise ValueError("Forneça resultados não vazios do ensemble de autocorrelação")

    fig, ax = plt.subplots(figsize=(11.2, 5.2), constrained_layout=True)

    for cid, res in ensemble_results.items():
        x = res["x"]
        color = CORPUS_COLORS.get(cid, "#333333")
        label = CORPUS_LABELS.get(cid, cid)
        ax.fill_between(x, res["Cc_p025"], res["Cc_p975"], color=color, alpha=0.14)
        ax.fill_between(x, res["Cc_p25"], res["Cc_p75"], color=color, alpha=0.28)
        ax.semilogx(
            x,
            res["Cc_median"],
            color=color,
            lw=2.0,
            label=(
                f"{label} — mediana (pico={res['peak_cc_median']:.4f} "
                f"[{res['peak_cc_p025']:.4f}; {res['peak_cc_p975']:.4f}])"
            ),
        )
        if fixed_analyses is not None and cid in fixed_analyses:
            cc_fix = [p["cumulative_autocorrelation"] for p in fixed_analyses[cid]["curve"][1:]]
            xf, yf = adjacent_average(cc_fix, window=min(res["smooth_window"], len(cc_fix)))
            if len(xf):
                ax.semilogx(xf, yf, color=color, ls="--", lw=1.2, alpha=0.85, label=f"{label} (tabela fixa)")

    first = next(iter(ensemble_results.values()))
    ax.axhline(0.0, color="#555555", lw=0.8)
    ax.set(
        title=(
            f"Figura 2 sob {first['num_tables']} tabelas aleatórias ({first['mode']}): "
            f"Cc(l) suavizada por {first['smooth_window']} pts (IQR 25–75% e faixa 95%)"
        ),
        xlabel="Lag l (bits)",
        ylabel="Cc(l), sem normalização",
    )
    ax.grid(True, which="both", alpha=0.20)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8.3, loc="upper right")
    return _maybe_save(fig, save_path)


def plot_ensemble_convergence(
    df_convergence,
    *,
    highlight_n: tuple[int, ...] = (300, 2000),
    save_path: str | Path | None = None,
) -> Figure:
    """Mostra a convergência de α (mediana, faixa 95% e meia-largura do IC 95%) conforme N cresce."""
    if df_convergence is None or len(df_convergence) == 0:
        raise ValueError("DataFrame de convergência vazio")

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), constrained_layout=True)

    for cid, grp in df_convergence.groupby("corpus", sort=False):
        grp_sorted = grp.sort_values("N_tabelas")
        ns = grp_sorted["N_tabelas"].to_numpy()
        color = CORPUS_COLORS.get(cid, "#333333")
        label = grp_sorted["descricao"].iloc[0]
        ls = _corpus_linestyle(cid)

        axes[0].fill_between(
            ns, grp_sorted["alpha_p025"], grp_sorted["alpha_p975"], color=color, alpha=0.08
        )
        axes[0].plot(ns, grp_sorted["alpha_mediana"], color=color, ls=ls, marker="o", ms=3.5, lw=1.8, label=label)
        axes[1].plot(
            ns,
            grp_sorted["ic95_mediana_meia_largura"],
            color=color,
            ls=ls,
            marker="o",
            ms=3.5,
            lw=1.7,
            label=label,
        )

    for n_mark in highlight_n:
        for ax in axes:
            ax.axvline(n_mark, ls="--", color="#444444", lw=1.0, alpha=0.75)
        axes[0].text(
            n_mark, 0.96, f" N={n_mark}", transform=axes[0].get_xaxis_transform(),
            fontsize=8.5, va="top", ha="left", color="#333333",
        )

    axes[0].axhline(0.5, ls=":", color="#555555", lw=1.0, label="α = 0,5 (referência)")
    axes[0].axhline(
        TABLE2_SECTIONS["all"]["exponent"],
        ls="-.",
        color="#8B0000",
        lw=1.1,
        label=f"α = {TABLE2_SECTIONS['all']['exponent']} (EVA Tabela 2)",
    )
    axes[0].set(
        xscale="log",
        title="Estabilização da mediana e da faixa empírica 95% de α",
        xlabel="Número de tabelas sorteadas (N)",
        ylabel="Expoente α",
    )
    axes[1].set(
        xscale="log",
        yscale="log",
        title="Meia-largura do IC 95% bootstrap da mediana (escala ∝ 1/√N)",
        xlabel="Número de tabelas sorteadas (N)",
        ylabel="± Margem de erro 95% na mediana de α",
    )
    for ax in axes:
        ax.grid(True, which="both", alpha=0.20)
        ax.legend(fontsize=8.0, loc="best")

    fig.suptitle(
        "Convergência Monte Carlo do ensemble de tabelas de 5 bits conforme N cresce",
        fontsize=11.5,
    )
    return _maybe_save(fig, save_path)


def plot_ensemble_n_comparison(
    summaries_a: Mapping[str, dict],
    arrays_a: Mapping[str, Mapping[str, np.ndarray]],
    summaries_b: Mapping[str, dict],
    arrays_b: Mapping[str, Mapping[str, np.ndarray]],
    *,
    label_a: str = "N = 300 tabelas",
    label_b: str = "N = 2.000 tabelas",
    fit_key: str = "2000",
    save_path: str | Path | None = None,
) -> Figure:
    """Compara lado a lado todos os corpora sob dois tamanhos de ensemble (ex.: N=300 vs. N=2.000)."""
    if not arrays_a or not arrays_b:
        raise ValueError("Forneça resultados não vazios para ambos os tamanhos de ensemble")

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), sharey=True, constrained_layout=True)
    panels = [
        (axes[0], summaries_a, arrays_a, label_a),
        (axes[1], summaries_b, arrays_b, label_b),
    ]

    for ax, summaries, arrays_map, panel_label in panels:
        max_lag_overall = 1
        for cid, arrays in arrays_map.items():
            lags = arrays["lags"]
            max_lag_overall = max(max_lag_overall, int(lags[-1]))
            color = CORPUS_COLORS.get(cid, "#333333")
            name = CORPUS_LABELS.get(cid, cid)
            alpha_info = summaries[cid]["alpha_summary"].get(fit_key)
            legend_label = (
                f"{name} (α={alpha_info['median']:.3f} [{alpha_info['p025']:.3f}–{alpha_info['p975']:.3f}])"
                if alpha_info
                else name
            )
            ls = _corpus_linestyle(cid)
            ax.fill_between(lags, arrays["F_p025"], arrays["F_p975"], color=color, alpha=0.10)
            ax.fill_between(lags, arrays["F_p25"], arrays["F_p75"], color=color, alpha=0.22)
            ax.loglog(lags, arrays["F_median"], color=color, ls=ls, lw=1.8, label=legend_label)

        x_ref = np.geomspace(1, max_lag_overall, 200)
        ax.loglog(x_ref, np.sqrt(x_ref), ls=":", color="#555555", lw=1.2, label="Referência √l (α=0,5)")
        x_asym = x_ref[x_ref >= 2000]
        if len(x_asym):
            ref = TABLE2_SECTIONS["all"]
            ax.loglog(
                x_asym,
                ref["amplitude"] * (x_asym ** ref["exponent"]),
                ls="-.",
                color="#8B0000",
                lw=1.3,
                label=f"Tabela 2 ({ref['amplitude']}·l^{ref['exponent']})",
            )
        ax.set(
            title=panel_label,
            xlabel="Escala l (bits)",
            ylabel="F(l)",
        )
        ax.grid(True, which="both", alpha=0.20)
        ax.legend(fontsize=7.6, loc="upper left")

    fig.suptitle(
        f"Comparação de todos os corpora: {label_a} vs. {label_b}\n"
        f"Mediana, IQR (25–75%) e faixa empírica 95% [p2,5–p97,5] | legenda: α({fit_key}–N/10)",
        fontsize=11.5,
    )
    return _maybe_save(fig, save_path)



def plot_similar_token_repetition(
    analyses: Mapping[str, dict],
    *,
    max_gap: int = 100,
    inset_corpus: str = "eva",
    show_inset: bool = True,
    save_path: str | Path | None = None,
) -> Figure:
    """Reproduz a Figura 3 de Schinner (2007): P_n de tokens similares (<= 30%) + inset Eq. (12)."""
    if not analyses:
        raise ValueError("Forneça ao menos uma análise de tokens similares para plotar")

    markers = {
        "eva": ("s", True),
        "vulgate": ("v", False),
        "chinese": ("o", True),
        "idra_rabba": ("*", True),
        "luther": ("^", False),
        "alice": ("D", False),
        "v101_eva": ("P", True),
        "v101_native": ("X", True),
    }

    fig, ax = plt.subplots(figsize=(10.2, 5.6), constrained_layout=True)

    for cid, result in analyses.items():
        n_vals = np.asarray(result["n"], dtype=np.int64)
        probs = np.asarray(result["probabilities"], dtype=np.float64)
        mask = n_vals <= max_gap
        marker, filled = markers.get(cid, ("o", True))
        color = CORPUS_COLORS.get(cid, "#333333")
        ax.plot(
            n_vals[mask],
            probs[mask],
            linestyle="none",
            marker=marker,
            markersize=4.5,
            color=color,
            markerfacecolor=color if filled else "white",
            markeredgewidth=1.0,
            alpha=0.90,
            label=CORPUS_LABELS.get(cid, cid),
        )

    ax.set(
        title="Distância de repetição de tokens similares (dissimilaridade ≤ 30%) — estilo Figura 3",
        xlabel="Distância de repetição n (outros tokens entre ocorrências similares)",
        ylabel=r"$P_n$",
        xlim=(-1.5, max_gap + 1.5),
    )
    ax.grid(True, alpha=0.20)
    ax.spines[["top", "right"]].set_visible(False)
    if show_inset and inset_corpus in analyses:
        ax.legend(fontsize=8.6, loc="upper left", bbox_to_anchor=(0.12, 0.99), framealpha=0.93)
    else:
        ax.legend(fontsize=9.0, loc="upper right", framealpha=0.93)

    if show_inset and inset_corpus in analyses:
        res_in = analyses[inset_corpus]
        n_in = np.asarray(res_in["n"], dtype=np.float64)
        p_in = np.asarray(res_in["probabilities"], dtype=np.float64)
        mask_in = (n_in <= max_gap) & (p_in > 0.0)
        inset_ax = ax.inset_axes([0.45, 0.38, 0.52, 0.55])
        color_in = CORPUS_COLORS.get(inset_corpus, "#D55E00")
        inset_ax.semilogy(
            n_in[mask_in],
            p_in[mask_in],
            linestyle="none",
            marker="s",
            markersize=3.2,
            markerfacecolor="white",
            markeredgecolor=color_in,
            markeredgewidth=0.9,
            label=CORPUS_LABELS.get(inset_corpus, inset_corpus),
        )
        fit_in = res_in.get("fit")
        x_dense = np.linspace(0.0, float(max_gap), 300)
        if fit_in is not None:
            y_fit = eq12_model(x_dense, fit_in["a"], fit_in["b"], fit_in["q"])
            inset_ax.semilogy(
                x_dense,
                y_fit,
                color="#111111",
                lw=1.5,
                label=(
                    f"Ajuste Eq. (12): a={fit_in['a']:.2f}, "
                    f"b={fit_in['b']:.3f}, q={fit_in['q']:.4f}"
                ),
            )
        if inset_corpus == "eva":
            y_ref = eq12_model(
                x_dense,
                FIGURE3_SIMILAR_FIT["a"],
                FIGURE3_SIMILAR_FIT["b"],
                FIGURE3_SIMILAR_FIT["q"],
            )
            inset_ax.semilogy(
                x_dense,
                y_ref,
                color="#666666",
                ls="--",
                lw=1.1,
                label="Schinner (2007) Eq. (12)",
            )
        inset_ax.set_xlabel("n", fontsize=8.0)
        inset_ax.set_ylabel(r"$P_n$ (log)", fontsize=8.0)
        inset_ax.tick_params(labelsize=7.5)
        inset_ax.grid(True, which="both", alpha=0.20)
        inset_ax.legend(fontsize=7.2, loc="upper right")

    return _maybe_save(fig, save_path)


def plot_similar_token_scrambled(
    analyses: Mapping[str, dict],
    *,
    max_gap: int = 50,
    save_path: str | Path | None = None,
) -> Figure:
    """Reproduz a Figura 4 de Schinner (2007): originais vs. versões com tokens embaralhados."""
    if not analyses:
        raise ValueError("Forneça ao menos uma análise com versão embaralhada para plotar")

    markers = {"eva": "s", "vulgate": "v", "chinese": "o", "idra_rabba": "*", "luther": "^", "alice": "D"}
    fig, ax = plt.subplots(figsize=(9.8, 5.2), constrained_layout=True)

    plotted_any = False
    for cid, result in analyses.items():
        n_vals = np.asarray(result["n"], dtype=np.int64)
        probs = np.asarray(result["probabilities"], dtype=np.float64)
        mask = n_vals <= max_gap
        color = CORPUS_COLORS.get(cid, "#333333")
        marker = markers.get(cid, "o")
        label_base = CORPUS_LABELS.get(cid, cid)

        ax.plot(
            n_vals[mask],
            probs[mask],
            color=color,
            marker=marker,
            markersize=4.5,
            lw=1.2,
            label=label_base,
        )
        plotted_any = True

        scr = result.get("scrambled")
        if scr is not None:
            p_scr = np.asarray(scr["probabilities"], dtype=np.float64)
            ax.plot(
                n_vals[mask],
                p_scr[mask],
                color=color,
                ls="--",
                marker=marker,
                markersize=4.5,
                markerfacecolor="white",
                markeredgewidth=1.0,
                lw=1.1,
                alpha=0.85,
                label=f"{label_base} (embaralhado)",
            )

    if not plotted_any:
        raise ValueError("Nenhuma curva válida encontrada para plotar")

    ax.set(
        title="Efeito do embaralhamento de tokens em P_n (dissimilaridade ≤ 30%) — estilo Figura 4",
        xlabel="Distância de repetição n",
        ylabel=r"$P_n$",
        xlim=(-0.8, max_gap + 0.8),
    )
    ax.grid(True, alpha=0.20)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8.8, loc="upper right")
    return _maybe_save(fig, save_path)


def plot_selected_token_repetition(
    vms_analysis: dict,
    control_analysis: dict,
    *,
    vms_label: str = "EVA — token inicia com <q>",
    control_label: str = 'Lutero — token "und"',
    max_gap: int = 50,
    show_scrambled: bool = True,
    save_path: str | Path | None = None,
) -> Figure:
    """Reproduz a Figura 5 de Schinner (2007): tokens selecionados + ajuste Eq. (13)."""
    fig, ax = plt.subplots(figsize=(9.8, 5.2), constrained_layout=True)

    n_vms = np.asarray(vms_analysis["n"], dtype=np.int64)
    p_vms = np.asarray(vms_analysis["probabilities"], dtype=np.float64)
    mask_v = n_vms <= max_gap

    ax.plot(
        n_vms[mask_v],
        p_vms[mask_v],
        linestyle="none",
        marker="s",
        markersize=5.0,
        color=CORPUS_COLORS["eva"],
        label=vms_label,
    )

    fit_v = vms_analysis.get("fit")
    if fit_v is not None:
        x_dense = np.linspace(0.0, float(max_gap), 300)
        y_fit = eq13_model(x_dense, fit_v["alpha"], fit_v["p1"], fit_v["p2"])
        ax.plot(
            x_dense,
            y_fit,
            color="#111111",
            lw=1.7,
            label=(
                f"Ajuste Eq. (13): α={fit_v['alpha']:.3f}, "
                f"p₁={fit_v['p1']:.3f}, p₂={fit_v['p2']:.3f}"
            ),
        )

    n_ctrl = np.asarray(control_analysis["n"], dtype=np.int64)
    p_ctrl = np.asarray(control_analysis["probabilities"], dtype=np.float64)
    mask_c = n_ctrl <= max_gap
    ax.plot(
        n_ctrl[mask_c],
        p_ctrl[mask_c],
        linestyle="none",
        marker="o",
        markersize=5.0,
        markerfacecolor="white",
        markeredgecolor=CORPUS_COLORS["luther"],
        markeredgewidth=1.2,
        label=control_label,
    )

    if show_scrambled and vms_analysis.get("scrambled") is not None:
        scr = vms_analysis["scrambled"]
        p_scr = np.asarray(scr["probabilities"], dtype=np.float64)
        ax.plot(
            n_vms[mask_v],
            p_scr[mask_v],
            linestyle=":",
            marker="^",
            markersize=3.8,
            color="#666666",
            markerfacecolor="white",
            lw=1.0,
            alpha=0.85,
            label="EVA <q> (tokens embaralhados — geométrica simples)",
        )

    ax.set(
        title="Distância de repetição de tokens selecionados — estilo Figura 5",
        xlabel="Distância de repetição n",
        ylabel=r"$P_n$",
        xlim=(-0.8, max_gap + 0.8),
    )
    ax.grid(True, alpha=0.20)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8.6, loc="upper right")
    return _maybe_save(fig, save_path)


def plot_table3_conditions(
    table3_analyses: Mapping[str, dict],
    *,
    max_gap: int = 60,
    save_path: str | Path | None = None,
) -> Figure:
    """Plota as 5 condições da Tabela 3 em escala semi-log com ajustes Eq. (13) e crossovers x_C."""
    if not table3_analyses:
        raise ValueError("Forneça ao menos uma condição da Tabela 3 para plotar")

    cond_names = list(table3_analyses)
    n_panels = len(cond_names)
    ncols = 3 if n_panels > 2 else n_panels
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.6 * ncols, 3.9 * nrows), constrained_layout=True
    )
    axes_flat = np.atleast_1d(axes).ravel()

    x_dense = np.linspace(0.0, float(max_gap), 250)
    for ax, cond_name in zip(axes_flat, cond_names):
        res = table3_analyses[cond_name]
        n_vals = np.asarray(res["n"], dtype=np.float64)
        probs = np.asarray(res["probabilities"], dtype=np.float64)
        mask = (n_vals <= max_gap) & (probs > 0.0)
        ax.semilogy(
            n_vals[mask],
            probs[mask],
            linestyle="none",
            marker="s",
            markersize=3.4,
            color=CORPUS_COLORS["eva"],
            alpha=0.85,
            label="EVA empírico",
        )
        fit = res.get("fit")
        if fit is not None:
            y_mix = eq13_model(x_dense, fit["alpha"], fit["p1"], fit["p2"])
            ax.semilogy(x_dense, y_mix, color="#111111", lw=1.5, label="Mistura Eq. (13)")
            ax.semilogy(
                x_dense,
                fit["single_p"] * np.power(1.0 - fit["single_p"], x_dense),
                color="#0072B2",
                ls=":",
                lw=1.2,
                label="Geométrica simples",
            )
            xc = fit.get("crossover")
            if xc is not None and 0.0 <= xc <= max_gap:
                ax.axvline(xc, color="#8B0000", ls="--", lw=1.1, label=f"x_C = {xc:.1f}")

        ref = TABLE3_SELECTED.get(cond_name)
        subtitle = res.get("label", cond_name)
        if ref is not None:
            subtitle += f" (ref. x_C={ref['crossover']})"
        ax.set(title=subtitle, xlabel="n", ylabel=r"$P_n$ (log)")
        ax.grid(True, which="both", alpha=0.20)
        ax.legend(fontsize=7.3, loc="upper right")

    for extra_ax in axes_flat[n_panels:]:
        extra_ax.axis("off")

    fig.suptitle(
        "Tabela 3 de Schinner (2007): mistura de duas geométricas Eq. (13) vs. geométrica simples",
        fontsize=11.5,
    )
    return _maybe_save(fig, save_path)


# ---------------------------------------------------------------------------
# Visualizações de sensibilidade e limitações metodológicas de alpha
# ---------------------------------------------------------------------------


def plot_lag_grid_convergence(
    df_lag_grid,
    *,
    save_path: str | Path | None = None,
) -> Figure:
    """Mostra o desvio |α(num_lags) − α(grade máxima)| na grade logarítmica vs. linear."""
    if df_lag_grid is None or len(df_lag_grid) == 0:
        raise ValueError("DataFrame de sensibilidade da grade de lags vazio")

    delta_cols = [c for c in df_lag_grid.columns if c.startswith("delta_vs_log")]
    if not delta_cols:
        raise ValueError("Coluna delta_vs_log* não encontrada no DataFrame")
    delta_col = delta_cols[0]
    ref_label = delta_col.replace("delta_vs_", "")

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8), constrained_layout=True)

    df_log = df_lag_grid[df_lag_grid["tipo_grade"] == "logarítmica"]
    for cid, grp in df_log.groupby("corpus", sort=False):
        grp_s = grp.sort_values("num_lags_grade")
        color = CORPUS_COLORS.get(cid, None)
        axes[0].plot(
            grp_s["num_lags_grade"],
            grp_s[delta_col].abs(),
            marker="o",
            lw=1.7,
            color=color,
            label=grp_s["descricao"].iloc[0],
        )
    axes[0].axvline(100, ls="--", color="#333333", lw=1.1, label="Padrão do projeto (num_lags = 100)")
    axes[0].set_xscale("log")
    axes[0].set(
        title=f"Convergência da grade logarítmica vs. {ref_label}",
        xlabel="Número de lags pedidos na grade logarítmica",
        ylabel=f"|α(num_lags) − α({ref_label})|",
    )
    axes[0].grid(True, which="both", alpha=0.22)
    axes[0].legend(fontsize=8.0, loc="upper right")

    df_lin = df_lag_grid[df_lag_grid["tipo_grade"] == "linear"]
    df_100 = df_log[df_log["num_lags_grade"] == 100]
    if len(df_lin) and len(df_100):
        merged = df_100[["corpus", "descricao", delta_col]].merge(
            df_lin[["corpus", delta_col]], on="corpus", suffixes=("_log100", "_linear")
        )
        y_pos = np.arange(len(merged))
        axes[1].barh(
            y_pos - 0.18,
            merged[f"{delta_col}_log100"].abs(),
            height=0.34,
            color="#0072B2",
            alpha=0.85,
            label="Grade logarítmica (100 pts)",
        )
        axes[1].barh(
            y_pos + 0.18,
            merged[f"{delta_col}_linear"].abs(),
            height=0.34,
            color="#D55E00",
            alpha=0.85,
            label="Grade linear (~500 pts)",
        )
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels(merged["descricao"], fontsize=8.5)
        axes[1].invert_yaxis()
        axes[1].set(
            title="Grade logarítmica (100 pts) vs. linear (~500 pts)",
            xlabel=f"Desvio absoluto |Δα| frente a {ref_label}",
        )
        axes[1].grid(True, axis="x", alpha=0.22)
        axes[1].legend(fontsize=8.3, loc="lower right")
    else:
        axes[1].axis("off")

    fig.suptitle(
        "Eixo 1 — Densidade e espaçamento da grade de lags (efeito numérico pequeno)",
        fontsize=11.5,
    )
    return _maybe_save(fig, save_path)


def plot_lmin_sweep(
    df_lmin,
    *,
    save_path: str | Path | None = None,
) -> Figure:
    """Mostra o trade-off viés vs. variância ao variar l_min de 10 até 15.000 bits."""
    if df_lmin is None or len(df_lmin) == 0:
        raise ValueError("DataFrame de varredura de l_min vazio")

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2), constrained_layout=True)

    for cid, grp in df_lmin.groupby("corpus", sort=False):
        grp_s = grp.sort_values("l_min")
        lmins = grp_s["l_min"].to_numpy()
        color = CORPUS_COLORS.get(cid, "#333333")
        ls = _corpus_linestyle(cid)
        label = grp_s["descricao"].iloc[0]

        axes[0].fill_between(
            lmins, grp_s["alpha_p025"], grp_s["alpha_p975"], color=color, alpha=0.08
        )
        axes[0].plot(
            lmins, grp_s["alpha_mediana"], color=color, ls=ls, marker="o", ms=3.5, lw=1.8, label=label
        )
        axes[1].plot(
            lmins,
            grp_s["largura_faixa_95"],
            color=color,
            ls=ls,
            marker="o",
            ms=3.5,
            lw=1.8,
            label=label,
        )

    axes[0].axhline(0.5, ls=":", color="#555555", lw=1.1, label="α = 0,5 (referência)")
    axes[0].axhline(
        TABLE2_SECTIONS["all"]["exponent"],
        ls="-.",
        color="#8B0000",
        lw=1.1,
        label=f"α = {TABLE2_SECTIONS['all']['exponent']} (EVA Tabela 2)",
    )
    for ax in axes:
        ax.axvline(2000, ls="--", color="#333333", lw=1.0, alpha=0.75)
        ax.axvline(5000, ls=":", color="#666666", lw=1.0, alpha=0.75)
        ax.set_xscale("log")
        ax.grid(True, which="both", alpha=0.22)
        ax.legend(fontsize=7.8, loc="best")

    axes[0].set(
        title="Mediana e faixa empírica 95% de α em [l_min, N/10]",
        xlabel="Limite inferior de ajuste l_min (bits)",
        ylabel="Expoente α",
    )
    axes[1].set(
        title="Explosão da largura da faixa 95% [p97,5 − p2,5] conforme l_min cresce",
        xlabel="Limite inferior de ajuste l_min (bits)",
        ylabel="Largura da faixa empírica 95% (Δα)",
    )
    fig.suptitle(
        "Eixo 2 — Recorte assintótico l_min: viés de curto alcance (l_min baixo) vs. explosão de variância (l_min alto)",
        fontsize=11.3,
    )
    return _maybe_save(fig, save_path)


def plot_lmax_sensitivity(
    df_lmax,
    *,
    save_path: str | Path | None = None,
) -> Figure:
    """Mostra o efeito de relaxar o limite superior l_max (N/20, N/10, N/5, N/3)."""
    if df_lmax is None or len(df_lmax) == 0:
        raise ValueError("DataFrame de sensibilidade a l_max vazio")

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.9), constrained_layout=True)
    order = sorted(df_lmax["divisor"].unique(), reverse=True)
    x_pos = np.arange(len(order))
    x_labels = [f"N/{d}" for d in order]

    for cid, grp in df_lmax.groupby("corpus", sort=False):
        grp_s = grp.set_index("divisor").reindex(order).reset_index()
        color = CORPUS_COLORS.get(cid, "#333333")
        ls = _corpus_linestyle(cid)
        label = grp_s["descricao"].iloc[0]

        axes[0].fill_between(
            x_pos, grp_s["alpha_p025"], grp_s["alpha_p975"], color=color, alpha=0.08
        )
        axes[0].plot(
            x_pos, grp_s["alpha_mediana"], color=color, ls=ls, marker="o", ms=4.2, lw=1.8, label=label
        )
        axes[1].plot(
            x_pos, grp_s["largura_faixa_95"], color=color, ls=ls, marker="s", ms=4.2, lw=1.8, label=label
        )

    axes[0].axhline(0.5, ls=":", color="#555555", lw=1.0)
    axes[0].axhline(TABLE2_SECTIONS["all"]["exponent"], ls="-.", color="#8B0000", lw=1.0)
    for ax in axes:
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels)
        if 10 in order:
            ax.axvline(order.index(10), ls="--", color="#333333", lw=1.0, alpha=0.7)
        ax.grid(True, alpha=0.22)
        ax.legend(fontsize=8.0, loc="best")

    axes[0].set(
        title="Queda sistemática da mediana de α ao estender l_max além de N/10",
        xlabel="Limite superior l_max",
        ylabel="Expoente α",
    )
    axes[1].set(
        title="Aumento da largura da faixa 95% na cauda com poucos blocos independentes",
        xlabel="Limite superior l_max",
        ylabel="Largura da faixa empírica 95% (Δα)",
    )
    fig.suptitle(
        "Sensibilidade ao limite superior l_max (l_min = 2.000 bits)",
        fontsize=11.3,
    )
    return _maybe_save(fig, save_path)


def plot_structural_shuffling(
    df_shuf,
    *,
    min_lag: int = 2000,
    metodo: str = "F(l)",
    save_path: str | Path | None = None,
) -> Figure:
    """Compara o efeito do embaralhamento estrutural (N constante) em EVA vs. textos naturais."""
    if df_shuf is None or len(df_shuf) == 0:
        raise ValueError("DataFrame de embaralhamento estrutural vazio")

    sub = df_shuf[(df_shuf["l_min"] == int(min_lag)) & (df_shuf["metodo"] == metodo)]
    if len(sub) == 0:
        raise ValueError(f"Sem dados para l_min={min_lag} e metodo={metodo!r}")

    cids = list(sub["corpus"].drop_duplicates())
    variants = [
        ("original", "Ordem original", "#1B7837"),
        ("macro_embaralhado", "Fólios / capítulos embaralhados (mesmo N)", "#D55E00"),
        ("linhas_embaralhadas", "Linhas embaralhadas (mesmo N)", "#0072B2"),
        ("tokens_embaralhados", "Tokens embaralhados (mesmo N)", "#777777"),
    ]
    present_vars = [v for v in variants if v[0] in set(sub["variante"])]

    fig, ax = plt.subplots(figsize=(12.2, 5.4), constrained_layout=True)
    x = np.arange(len(cids))
    width = 0.78 / max(len(present_vars), 1)

    for idx, (vkey, vlabel, vcolor) in enumerate(present_vars):
        offsets = x + (idx - 0.5 * (len(present_vars) - 1)) * width
        meds, err_lo, err_hi = [], [], []
        for cid in cids:
            row = sub[(sub["corpus"] == cid) & (sub["variante"] == vkey)]
            if len(row):
                r = row.iloc[0]
                meds.append(float(r["alpha_mediana"]))
                err_lo.append(max(0.0, float(r["alpha_mediana"] - r["alpha_p025"])))
                err_hi.append(max(0.0, float(r["alpha_p975"] - r["alpha_mediana"])))
            else:
                meds.append(np.nan)
                err_lo.append(0.0)
                err_hi.append(0.0)
        bars = ax.bar(
            offsets,
            meds,
            width=width * 0.92,
            color=vcolor,
            alpha=0.82,
            label=vlabel,
            yerr=[err_lo, err_hi],
            capsize=3,
            error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
        )
        for bar, med in zip(bars, meds):
            if np.isfinite(med):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    med + 0.012,
                    f"{med:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold",
                    color="#111111",
                )

    ax.axhline(0.5, ls=":", color="#555555", lw=1.2, label="α = 0,5 (sem memória)")
    ax.axhline(
        TABLE2_SECTIONS["all"]["exponent"],
        ls="--",
        color="#8B0000",
        lw=1.1,
        label=f"α = {TABLE2_SECTIONS['all']['exponent']} (EVA Tabela 2)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([CORPUS_LABELS.get(c, c) for c in cids], fontsize=9.2)
    ax.set(
        title=(
            f"Eixo 3 — Não-estacionariedade macroscópica com comprimento N constante "
            f"({metodo}, [{min_lag:,} – N/10])".replace(",", ".")
        ),
        ylabel="Mediana de α (barras de erro = faixa empírica 95% das tabelas)",
        ylim=(0.30, 0.98),
    )
    ax.grid(True, axis="y", alpha=0.22)
    ax.legend(fontsize=8.2, loc="upper right", ncol=2)
    return _maybe_save(fig, save_path)


def plot_estimator_comparison(
    df_est,
    *,
    include_two_regime: bool = False,
    save_path: str | Path | None = None,
) -> Figure:
    """Compara estimadores alternativos (OLS, WLS 1/l, DFA-1 e opcionalmente Dois regimes)."""
    if df_est is None or len(df_est) == 0:
        raise ValueError("DataFrame de estimadores vazio")

    df = df_est if include_two_regime else df_est[df_est["estimador"] != "two_regime"]
    cids = list(df["corpus"].drop_duplicates())
    est_keys = list(df["estimador"].drop_duplicates())
    est_labels = {
        k: df[df["estimador"] == k]["descricao_estimador"].iloc[0] for k in est_keys
    }
    est_colors = {
        "ols_2k": "#D55E00",
        "ols_5k": "#E69F00",
        "wls_2k": "#0072B2",
        "two_regime": "#CC79A7",
        "dfa1_2k": "#009E73",
        "dfa1_100": "#56B4E9",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.4), constrained_layout=True)
    x = np.arange(len(cids))
    offsets_base = np.linspace(-0.30, 0.30, max(len(est_keys), 1))

    for idx, ekey in enumerate(est_keys):
        color = est_colors.get(ekey, "#333333")
        meds, lo, hi, widths = [], [], [], []
        for cid in cids:
            row = df[(df["corpus"] == cid) & (df["estimador"] == ekey)]
            if len(row):
                r = row.iloc[0]
                meds.append(float(r["alpha_mediana"]))
                lo.append(max(0.0, float(r["alpha_mediana"] - r["alpha_p025"])))
                hi.append(max(0.0, float(r["alpha_p975"] - r["alpha_mediana"])))
                widths.append(float(r["largura_faixa_95"]))
            else:
                meds.append(np.nan)
                lo.append(0.0)
                hi.append(0.0)
                widths.append(np.nan)
        axes[0].errorbar(
            x + offsets_base[idx],
            meds,
            yerr=[lo, hi],
            fmt="o",
            ms=5.2,
            lw=1.8,
            capsize=3,
            color=color,
            label=est_labels[ekey],
        )
        axes[1].bar(
            x + offsets_base[idx],
            widths,
            width=0.58 / max(len(est_keys), 1),
            color=color,
            alpha=0.84,
            label=est_labels[ekey],
        )

    axes[0].axhline(0.5, ls=":", color="#555555", lw=1.2)
    axes[0].axhline(TABLE2_SECTIONS["all"]["exponent"], ls="--", color="#8B0000", lw=1.1)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([CORPUS_LABELS.get(c, c) for c in cids], rotation=18, ha="right", fontsize=8.8)
        ax.grid(True, axis="y", alpha=0.22)
        ax.legend(fontsize=7.8, loc="best")

    axes[0].set(
        title="Mediana e faixa empírica 95% de α por estimador",
        ylabel="Expoente α",
    )
    axes[1].set(
        title="Largura da faixa empírica 95% [p97,5 − p2,5] por estimador",
        ylabel="Largura da faixa 95% (Δα)",
    )
    fig.suptitle(
        "Eixo 4 — Comparação de estimadores sob as mesmas tabelas de 5 bits (OLS vs. WLS 1/l vs. DFA-1)",
        fontsize=11.4,
    )
    return _maybe_save(fig, save_path)


def plot_truncation_comparison(
    df_trunc,
    trunc_summaries: Mapping[str, dict],
    trunc_arrays: Mapping[str, Mapping[str, np.ndarray]],
    *,
    fit_key: str = "2000",
    token_limit: int | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Plota F(l) nos corpora truncados (esquerda) e α original vs. truncado (direita)."""
    if df_trunc is None or len(df_trunc) == 0 or not trunc_arrays:
        raise ValueError("Forneça tabela e curvas não vazias do experimento de truncamento")

    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.6), constrained_layout=True)
    max_lag_overall = 1

    for cid, arrays in trunc_arrays.items():
        lags = arrays["lags"]
        max_lag_overall = max(max_lag_overall, int(lags[-1]))
        color = CORPUS_COLORS.get(cid, "#333333")
        ls = _corpus_linestyle(cid)
        label = CORPUS_LABELS.get(cid, cid)
        a_info = trunc_summaries[cid]["alpha_summary"].get(fit_key)
        leg = (
            f"{label} (α={a_info['median']:.3f} [{a_info['p025']:.2f}–{a_info['p975']:.2f}])"
            if a_info
            else label
        )
        axes[0].fill_between(lags, arrays["F_p025"], arrays["F_p975"], color=color, alpha=0.09)
        axes[0].fill_between(lags, arrays["F_p25"], arrays["F_p75"], color=color, alpha=0.20)
        axes[0].loglog(lags, arrays["F_median"], color=color, ls=ls, lw=1.8, label=leg)

    x_ref = np.geomspace(1, max_lag_overall, 200)
    axes[0].loglog(x_ref, np.sqrt(x_ref), ls=":", color="#555555", lw=1.2, label="Referência √l (α=0,5)")
    axes[0].set(
        title=(
            f"F(l) com todos os corpora truncados em {token_limit:,} tokens".replace(",", ".")
            if token_limit is not None
            else "F(l) nos corpora truncados pelo menor número de tokens"
        ),
        xlabel="Escala l (bits)",
        ylabel="F(l)",
    )
    axes[0].grid(True, which="both", alpha=0.20)
    axes[0].legend(fontsize=7.6, loc="upper left")

    y_pos = np.arange(len(df_trunc))[::-1]
    for y, (_, row) in zip(y_pos, df_trunc.iterrows()):
        cid = row["corpus"]
        color = CORPUS_COLORS.get(cid, "#333333")
        axes[1].errorbar(
            row["alpha_orig_med"],
            y + 0.14,
            xerr=[[row["alpha_orig_med"] - row["alpha_orig_p025"]], [row["alpha_orig_p975"] - row["alpha_orig_med"]]],
            fmt="o",
            ms=5.5,
            lw=1.7,
            capsize=3,
            color="#444444",
            alpha=0.85,
            label="Original (comprimento integral)" if y == y_pos[0] else None,
        )
        axes[1].errorbar(
            row["alpha_trunc_med"],
            y - 0.14,
            xerr=[[row["alpha_trunc_med"] - row["alpha_trunc_p025"]], [row["alpha_trunc_p975"] - row["alpha_trunc_med"]]],
            fmt="s",
            ms=5.5,
            lw=1.9,
            capsize=3,
            color=color,
            label="Truncado (mesmo nº de tokens)" if y == y_pos[0] else None,
        )
        axes[1].text(
            max(row["alpha_orig_p975"], row["alpha_trunc_p975"]) + 0.012,
            y,
            f"Δ={row['delta_mediana']:+.3f}",
            va="center",
            ha="left",
            fontsize=8.2,
            color="#222222",
        )

    axes[1].axvline(0.5, ls=":", color="#555555", lw=1.1)
    axes[1].axvline(TABLE2_SECTIONS["all"]["exponent"], ls="--", color="#8B0000", lw=1.0)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(df_trunc["descricao"], fontsize=8.8)
    axes[1].set(
        title=f"Expoente α [{fit_key}–N/10]: integral vs. truncado (mediana e faixa 95%)",
        xlabel="Expoente α",
        xlim=(0.35, 1.03),
        ylim=(-1.25, len(df_trunc) - 0.35),
    )
    axes[1].grid(True, axis="x", alpha=0.22)
    axes[1].legend(fontsize=8.2, loc="lower right", ncol=2, framealpha=0.94)

    first_sum = next(iter(trunc_summaries.values()))
    fig.suptitle(
        f"Controle de comprimento por truncamento — {MODE_LABELS.get(first_sum['mode'], first_sum['mode'])} "
        f"(N = {first_sum['parameters']['num_tables']} tabelas)",
        fontsize=11.3,
    )
    return _maybe_save(fig, save_path)


def plot_recipes_vs_idra(
    ensemble_summaries: Mapping[str, dict],
    ensemble_arrays: Mapping[str, Mapping[str, np.ndarray]],
    similar_analyses: Mapping[str, dict],
    *,
    labels: Mapping[str, str] | None = None,
    colors: Mapping[str, str] | None = None,
    fit_key: str = "2000",
    max_gap: int = 40,
    save_path: str | Path | None = None,
) -> Figure:
    """Compara a seção Recipes (EVA e v101 nativa) com Idra Rabba na Parte 1 e na Parte 2."""
    if not ensemble_arrays or not similar_analyses:
        raise ValueError("Forneça ensembles e análises de tokens similares para plotar")

    default_labels = {
        "eva_recipes": "EVA — Receitas (103r–116v)",
        "v101_native_recipes": "v101 nativa — Receitas (103r–116v)",
        "idra_rabba": "Idra Rabba (aramaico, 378 parágrafos)",
    }
    default_colors = {
        "eva_recipes": CORPUS_COLORS["eva"],
        "v101_native_recipes": CORPUS_COLORS["v101_native"],
        "idra_rabba": CORPUS_COLORS["idra_rabba"],
    }
    label_map = {**CORPUS_LABELS, **default_labels, **(dict(labels) if labels else {})}
    color_map = {**CORPUS_COLORS, **default_colors, **(dict(colors) if colors else {})}
    markers = {"eva_recipes": "s", "v101_native_recipes": "X", "idra_rabba": "*"}

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.4), constrained_layout=True)
    max_lag_overall = 1

    for cid, arrays in ensemble_arrays.items():
        lags = arrays["lags"]
        max_lag_overall = max(max_lag_overall, int(lags[-1]))
        color = color_map.get(cid, "#333333")
        ls = "--" if "v101_native" in cid else "-"
        a_info = ensemble_summaries[cid]["alpha_summary"].get(fit_key)
        base_name = label_map.get(cid, cid)
        leg = (
            f"{base_name} (α={a_info['median']:.3f} [{a_info['p025']:.2f}–{a_info['p975']:.2f}])"
            if a_info
            else base_name
        )
        axes[0].fill_between(lags, arrays["F_p025"], arrays["F_p975"], color=color, alpha=0.11)
        axes[0].fill_between(lags, arrays["F_p25"], arrays["F_p75"], color=color, alpha=0.24)
        axes[0].loglog(lags, arrays["F_median"], color=color, ls=ls, lw=2.0, label=leg)

    x_ref = np.geomspace(1, max_lag_overall, 200)
    axes[0].loglog(x_ref, np.sqrt(x_ref), ls=":", color="#555555", lw=1.2, label="Referência √l (α=0,5)")
    axes[0].set(
        title="Parte 1A — Flutuação F(l) e dispersão entre 2.000 tabelas",
        xlabel="Escala l (bits)",
        ylabel="F(l)",
    )
    axes[0].grid(True, which="both", alpha=0.20)
    axes[0].legend(fontsize=8.0, loc="upper left", framealpha=0.93)

    for cid, res in similar_analyses.items():
        n_vals = np.asarray(res["n"], dtype=np.int64)
        probs = np.asarray(res["probabilities"], dtype=np.float64)
        mask = n_vals <= max_gap
        color = color_map.get(cid, "#333333")
        marker = markers.get(cid, "o")
        p0, p1 = float(probs[0]), float(probs[1])
        ratio = p0 / p1 if p1 > 0 else float("nan")
        base_name = label_map.get(cid, cid)
        axes[1].plot(
            n_vals[mask],
            probs[mask],
            ls="-" if cid != "v101_native_recipes" else "--",
            lw=1.3,
            marker=marker,
            ms=5.2,
            color=color,
            alpha=0.90,
            label=f"{base_name} (P₀={p0:.4f}, P₀/P₁={ratio:.2f})",
        )

    axes[1].set(
        title="Parte 2 — Repetição de tokens similares (d ≤ 30%, sem tabela binária)",
        xlabel="Distância de repetição n (tokens intermediários)",
        ylabel=r"$P_n$",
        xlim=(-1.0, max_gap + 1.0),
    )
    axes[1].grid(True, alpha=0.20)
    axes[1].spines[["top", "right"]].set_visible(False)
    axes[1].legend(fontsize=8.0, loc="upper right", framealpha=0.93)

    first_sum = next(iter(ensemble_summaries.values()))
    fig.suptitle(
        "Comparação focal em parágrafos curtos: Seção Receitas (103r–116v, Currier B) vs. Idra Rabba\n"
        f"{MODE_LABELS.get(first_sum['mode'], first_sum['mode'])} (N_tab = {first_sum['parameters']['num_tables']})",
        fontsize=11.3,
    )
    return _maybe_save(fig, save_path)


def _comma(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def plot_matched_block_shuffling(
    df_blocks,
    *,
    min_lag: int = 2000,
    save_path: str | Path | None = None,
) -> Figure:
    """Mediana de α (faixa 95%) por corpus: ordem original vs. blocos embaralhados de mesmo tamanho."""
    if df_blocks is None or len(df_blocks) == 0:
        raise ValueError("DataFrame de embaralhamento por blocos vazio")
    sub = df_blocks[df_blocks["l_min"] == int(min_lag)]
    if len(sub) == 0:
        raise ValueError(f"Sem dados para l_min={min_lag}")
    cids = list(sub["corpus"].drop_duplicates())
    block_vars = sorted(
        {v for v in sub["variante"] if str(v).startswith("blocos_")},
        key=lambda v: int(str(v).split("_")[1]),
    )
    palette = ["#D55E00", "#E69F00", "#CC79A7"]
    variants = [("original", "Ordem original", "#1B7837")]
    if "unidades_naturais" in set(sub["variante"]):
        variants.append(("unidades_naturais", "Unidades naturais embaralhadas (fólio/capítulo/500 tokens)", "#0072B2"))
    for i, v in enumerate(block_vars):
        bits = int(str(v).split("_")[1])
        variants.append((v, f"Blocos de ~{bits:,} bits embaralhados".replace(",", "."), palette[i % len(palette)]))

    fig, ax = plt.subplots(figsize=(13.0, 5.6), constrained_layout=True)
    x = np.arange(len(cids))
    width = 0.82 / len(variants)
    for idx, (vkey, vlabel, vcolor) in enumerate(variants):
        offsets = x + (idx - 0.5 * (len(variants) - 1)) * width
        meds, lo, hi = [], [], []
        for cid in cids:
            row = sub[(sub["corpus"] == cid) & (sub["variante"] == vkey)]
            if len(row):
                r = row.iloc[0]
                meds.append(float(r["alpha_mediana"]))
                lo.append(max(0.0, float(r["alpha_mediana"] - r["alpha_p025"])))
                hi.append(max(0.0, float(r["alpha_p975"] - r["alpha_mediana"])))
            else:
                meds.append(np.nan)
                lo.append(0.0)
                hi.append(0.0)
        bars = ax.bar(
            offsets, meds, width=width * 0.92, color=vcolor, alpha=0.85, label=vlabel,
            yerr=[lo, hi], capsize=2.5, error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
        )
        for bar, med in zip(bars, meds):
            if np.isfinite(med):
                ax.text(bar.get_x() + bar.get_width() / 2.0, med + 0.01, _comma(med), ha="center",
                        va="bottom", fontsize=7, rotation=90)
    ax.axhline(0.5, color="#444444", ls=":", lw=1.2, label="α = 0,5 (sem memória)")
    ax.set_xticks(x)
    ax.set_xticklabels([CORPUS_LABELS.get(c, c) for c in cids], fontsize=9)
    ax.set_ylabel("Mediana de α (barras = faixa empírica 95%)")
    ax.set_ylim(0.2, 1.0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: _comma(v, 1)))
    lmin_txt = f"{int(min_lag):,}".replace(",", ".")
    ax.set_title(f"Embaralhamento macroscópico com N constante e blocos de mesmo tamanho em bits (F(l), [{lmin_txt}; N/10])")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    return _maybe_save(fig, save_path)


def plot_within_unit_token_shuffling(
    df_units,
    *,
    save_path: str | Path | None = None,
) -> Figure:
    """Razão P0/P1 da Parte 2: ordem original vs. tokens embaralhados dentro de linhas, fólios e globalmente."""
    if df_units is None or len(df_units) == 0:
        raise ValueError("DataFrame de embaralhamento intra-unidade vazio")
    cids = list(df_units["corpus"].drop_duplicates())
    variants = [
        ("original", "Ordem original", "#1B7837", "D"),
        ("line", "Embaralhado dentro de cada linha", "#0072B2", "o"),
        ("natural", "Embaralhado dentro de cada fólio/capítulo/bloco", "#D55E00", "s"),
        ("fixed", "Embaralhado dentro de blocos de ~170 tokens", "#E69F00", "^"),
        ("global", "Embaralhamento global", "#777777", "v"),
    ]
    present = [v for v in variants if v[0] in set(df_units["unidade"])]
    fig, ax = plt.subplots(figsize=(13.0, 6.0), constrained_layout=True)
    x = np.arange(len(cids))
    width = 0.8 / len(present)
    for idx, (ukey, ulabel, ucolor, marker) in enumerate(present):
        offs = x + (idx - 0.5 * (len(present) - 1)) * width
        for xi, cid in zip(offs, cids):
            row = df_units[(df_units["corpus"] == cid) & (df_units["unidade"] == ukey)]
            if not len(row):
                continue
            r = row.iloc[0]
            y = float(r["razao_P0_P1_media"])
            if ukey != "original" and r["razao_P0_P1_p025"] is not None and np.isfinite(r["razao_P0_P1_p025"]):
                ax.vlines(xi, float(r["razao_P0_P1_p025"]), float(r["razao_P0_P1_p975"]), color=ucolor, lw=1.4)
            ax.plot(xi, y, marker=marker, color=ucolor, ms=7 if ukey == "original" else 5.5,
                    mec="black" if ukey == "original" else ucolor, ls="none")
    handles = [Line2D([], [], marker=m, color=c, ls="none", label=lab) for _k, lab, c, m in present]
    handles.append(Line2D([], [], color="#444444", ls="--", label="P0/P1 = 1"))
    ax.axhline(1.0, color="#444444", ls="--", lw=1.0)
    ax.set_xticks(x)
    labels = {
        "eva_recipes": "EVA — Receitas",
        "v101_native_recipes": "v101 nativa — Receitas",
    }
    ax.set_xticklabels([labels.get(c, CORPUS_LABELS.get(c, c)) for c in cids], fontsize=8.5, rotation=15)
    ax.set_ylabel("Razão P0/P1 (barras = faixa 95% entre permutações)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: _comma(v, 1)))
    ax.set_ylim(0.0, 1.45)
    ax.set_title("Parte 2 — Razão P0/P1 sob embaralhamento de tokens dentro de cada unidade (d ≤ 30%)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(handles=handles, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    return _maybe_save(fig, save_path)
