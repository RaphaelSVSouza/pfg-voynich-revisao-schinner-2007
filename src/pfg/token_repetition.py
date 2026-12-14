"""Estatísticas de distância de repetição de tokens de Schinner (2007), Partes 2 e 3.

Implementa as duas análises finais do artigo:
- Parte 2 (pp. 100–103, Figuras 3–4, Eqs. 9–12): distribuição da distância de
  repetição $P_n$ entre tokens similares segundo distância de Levenshtein normalizada
  (dissimilaridade <= 30%), comparação com versões com tokens embaralhados e ajuste
  da fórmula interpoladora Eq. (12).
- Parte 3 (pp. 103–105, Figura 5, Eq. 13, Tabela 3): distribuição da distância de
  repetição $P_n$ entre tokens que satisfazem uma propriedade estrutural selecionada,
  ajuste da mistura de duas distribuições geométricas Eq. (13), ponto de crossover
  $x_C$ e comparação com distribuição geométrica simples.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
import math
import random

import numpy as np
from scipy.optimize import curve_fit

from pfg.preprocessing import PreparedCorpus
from pfg.references import TABLE3_SELECTED

TokenSeq = str | tuple[str, ...]

GALLOWS_DIGRAPHS: tuple[str, ...] = ("cfh", "ckh", "cph", "cth")


def _extract_token_sequences(
    source: PreparedCorpus | Sequence[str],
    *,
    use_atomic_symbols: bool = True,
) -> list[TokenSeq]:
    """Extrai sequência de tokens (ou tuplas de símbolos atômicos para v101 nativa)."""
    if isinstance(source, PreparedCorpus):
        if use_atomic_symbols and source.symbol_tokens is not None:
            return [tuple(sym_tok) for sym_tok in source.symbol_tokens]
        return list(source.tokens)
    return list(source)


def levenshtein_distance(
    a: Sequence[str],
    b: Sequence[str],
    *,
    max_distance: int | None = None,
) -> int:
    """Distância de edição de Levenshtein com corte antecipado opcional em banda."""
    la, lb = len(a), len(b)
    if max_distance is not None and abs(la - lb) > max_distance:
        return max_distance + 1
    if a == b:
        return 0
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la > lb:
        a, b = b, a
        la, lb = lb, la

    if max_distance is None:
        prev = list(range(lb + 1))
        for i in range(1, la + 1):
            ca = a[i - 1]
            curr = [i] + [0] * lb
            for j in range(1, lb + 1):
                cost = 0 if ca == b[j - 1] else 1
                curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            prev = curr
        return prev[lb]

    sentinel = max_distance + 1
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        ca = a[i - 1]
        lo = max(1, i - max_distance)
        hi = min(lb, i + max_distance)
        curr = [sentinel] * (lb + 1)
        if lo == 1:
            curr[0] = i
        row_min = curr[0]
        for j in range(lo, hi + 1):
            cost = 0 if ca == b[j - 1] else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_distance:
            return sentinel
        prev = curr
    return prev[lb]


def token_dissimilarity(a: Sequence[str], b: Sequence[str]) -> float:
    """Dissimilaridade percentual em [0, 100] conforme Schinner (2007), p. 101."""
    max_len = max(len(a), len(b))
    if max_len == 0:
        return 0.0
    return 100.0 * levenshtein_distance(a, b) / max_len


def build_similarity_neighbors(
    vocab: Sequence[TokenSeq],
    *,
    max_dissimilarity: float = 30.0,
) -> list[tuple[int, ...]]:
    """Constrói grafo exato de tipos similares (dissimilaridade <= max_dissimilarity).

    Combina índice de deleção única para k_max == 1 com poda exata por distância L1
    de histogramas de símbolos em NumPy e Levenshtein em banda para k_max >= 2.
    """
    if not (0.0 <= max_dissimilarity <= 100.0):
        raise ValueError("max_dissimilarity deve estar no intervalo [0, 100]")

    threshold = max_dissimilarity / 100.0
    n_vocab = len(vocab)
    neighbors: list[set[int]] = [{i} for i in range(n_vocab)]
    if n_vocab <= 1 or threshold == 0.0:
        return [tuple(s) for s in neighbors]

    by_len: dict[int, list[int]] = defaultdict(list)
    for idx, tok in enumerate(vocab):
        by_len[len(tok)].append(idx)
    lengths = sorted(by_len)

    symbol_index: dict[str, int] = {}
    for tok in vocab:
        for sym in tok:
            if sym not in symbol_index:
                symbol_index[sym] = len(symbol_index)
    n_symbols = len(symbol_index)

    def _freq_matrix(indices: list[int]) -> np.ndarray:
        mat = np.zeros((len(indices), n_symbols), dtype=np.int16)
        for row, idx in enumerate(indices):
            for sym in vocab[idx]:
                mat[row, symbol_index[sym]] += 1
        return mat

    freq_cache: dict[int, np.ndarray] = {}
    chunk = 256

    for length in lengths:
        if length == 0:
            continue
        k_max = int(math.floor(threshold * length + 1e-12))
        if k_max <= 0:
            continue

        idxs_l = by_len[length]
        if k_max == 1:
            # Pares de mesmo comprimento com distância 1 compartilham uma 1-deleção.
            sub_groups: dict[TokenSeq, list[int]] = defaultdict(list)
            for idx in idxs_l:
                tok = vocab[idx]
                for pos in range(length):
                    sub_groups[tok[:pos] + tok[pos + 1 :]].append(idx)
            for group in sub_groups.values():
                if len(group) > 1:
                    for a_i in range(len(group)):
                        u = group[a_i]
                        for b_i in range(a_i + 1, len(group)):
                            v = group[b_i]
                            neighbors[u].add(v)
                            neighbors[v].add(u)
            # Pares entre comprimento L e L-1 com distância 1.
            if (length - 1) in by_len:
                shorter_map = {vocab[idx]: idx for idx in by_len[length - 1]}
                for idx in idxs_l:
                    tok = vocab[idx]
                    for pos in range(length):
                        v = shorter_map.get(tok[:pos] + tok[pos + 1 :])
                        if v is not None:
                            neighbors[idx].add(v)
                            neighbors[v].add(idx)
            continue

        # Caso geral (k_max >= 2): poda L1 vetorizada + Levenshtein em banda.
        if length not in freq_cache:
            freq_cache[length] = _freq_matrix(idxs_l)
        mat_l = freq_cache[length]
        n_l = len(idxs_l)

        for start in range(0, n_l, chunk):
            end = min(start + chunk, n_l)
            diff = np.abs(mat_l[start:end, None, :] - mat_l[None, start:, :]).sum(axis=2)
            rows, cols = np.nonzero(diff <= 2 * k_max)
            for r, c in zip(rows.tolist(), cols.tolist()):
                a_i = start + r
                b_i = start + c
                if b_i <= a_i:
                    continue
                u, v = idxs_l[a_i], idxs_l[b_i]
                if levenshtein_distance(vocab[u], vocab[v], max_distance=k_max) <= k_max:
                    neighbors[u].add(v)
                    neighbors[v].add(u)

        for length2 in range(max(1, length - k_max), length):
            if length2 not in by_len:
                continue
            idxs_l2 = by_len[length2]
            if length2 not in freq_cache:
                freq_cache[length2] = _freq_matrix(idxs_l2)
            mat_l2 = freq_cache[length2]
            # Para |u| = L > L2 = |v|, sum(|c_u - c_v|) <= 2*k_max - (L - L2).
            l1_bound = 2 * k_max - (length - length2)
            for start in range(0, n_l, chunk):
                end = min(start + chunk, n_l)
                diff = np.abs(mat_l[start:end, None, :] - mat_l2[None, :, :]).sum(axis=2)
                rows, cols = np.nonzero(diff <= l1_bound)
                for r, c in zip(rows.tolist(), cols.tolist()):
                    u, v = idxs_l[start + r], idxs_l2[c]
                    if levenshtein_distance(vocab[u], vocab[v], max_distance=k_max) <= k_max:
                        neighbors[u].add(v)
                        neighbors[v].add(u)

    return [tuple(sorted(s)) for s in neighbors]


def _scan_similar_gaps(
    token_ids: np.ndarray,
    neighbors: Sequence[Sequence[int]],
    vocab_size: int,
) -> np.ndarray:
    """Varredura reversa exata: distância n = j - i - 1 até o próximo token similar."""
    n_tokens = len(token_ids)
    sentinel = n_tokens + 1
    next_pos = [sentinel] * vocab_size
    gaps: list[int] = []
    for i in range(n_tokens - 1, -1, -1):
        tid = int(token_ids[i])
        best = sentinel
        for nb in neighbors[tid]:
            pos = next_pos[nb]
            if pos < best:
                best = pos
        if best < sentinel:
            gaps.append(best - i - 1)
        next_pos[tid] = i
    gaps.reverse()
    return np.asarray(gaps, dtype=np.int32)


def similar_token_gaps(
    source: PreparedCorpus | Sequence[str],
    *,
    max_dissimilarity: float = 30.0,
) -> np.ndarray:
    """Retorna o vetor exato de distâncias n até o próximo token similar no corpus."""
    tokens = _extract_token_sequences(source)
    if len(tokens) < 2:
        return np.empty(0, dtype=np.int32)

    vocab_map: dict[TokenSeq, int] = {}
    token_ids = np.empty(len(tokens), dtype=np.int32)
    for i, tok in enumerate(tokens):
        tid = vocab_map.get(tok)
        if tid is None:
            tid = len(vocab_map)
            vocab_map[tok] = tid
        token_ids[i] = tid

    vocab = list(vocab_map.keys())
    neighbors = build_similarity_neighbors(vocab, max_dissimilarity=max_dissimilarity)
    return _scan_similar_gaps(token_ids, neighbors, len(vocab))


def _gap_distribution(gaps: np.ndarray, max_gap: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcula histograma de contagens e distribuição normalizada P_n para 0 <= n <= max_gap."""
    n_values = np.arange(max_gap + 1, dtype=np.int64)
    if len(gaps) == 0:
        zeros_c = np.zeros(max_gap + 1, dtype=np.int64)
        zeros_p = np.zeros(max_gap + 1, dtype=np.float64)
        return n_values, zeros_c, zeros_p
    clipped = gaps[gaps <= max_gap]
    counts = np.bincount(clipped, minlength=max_gap + 1).astype(np.int64)
    probs = counts / float(len(gaps))
    return n_values, counts, probs


def _r2_and_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    residuals = y_true - y_pred
    rmse = float(np.sqrt(np.mean(residuals * residuals)))
    ss_res = float(np.sum(residuals * residuals))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0
    return r2, rmse


def eq12_model(n: np.ndarray, a: float, b: float, q: float) -> np.ndarray:
    """Fórmula interpoladora Eq. (12) de Schinner (2007), p. 102."""
    n_arr = np.asarray(n, dtype=np.float64)
    return a * (1.0 - np.power(q, n_arr + 1.0)) / (1.0 + n_arr + b * n_arr * n_arr)


def fit_similar_distribution(
    n_values: np.ndarray,
    probs: np.ndarray,
) -> dict:
    """Ajusta a Eq. (12) à distribuição P_n de repetição de tokens similares."""
    ns = np.asarray(n_values, dtype=np.float64)
    ys = np.asarray(probs, dtype=np.float64)
    if len(ns) < 4 or not np.any(ys > 0.0):
        raise ValueError("Distribuição insuficiente para ajustar a Eq. (12)")

    p0 = [max(float(ys[0]) * 60.0, 0.5), 0.15, 0.985]
    bounds = ([1e-6, 0.0, 1e-6], [1e4, 1e2, 1.0 - 1e-9])
    popt, _ = curve_fit(eq12_model, ns, ys, p0=p0, bounds=bounds, maxfev=20_000)
    a, b, q = (float(popt[0]), float(popt[1]), float(popt[2]))
    fitted = eq12_model(ns, a, b, q)
    r2, rmse = _r2_and_rmse(ys, fitted)
    return {
        "a": a,
        "b": b,
        "q": q,
        "gamma": 1.0 - q,
        "r2": r2,
        "rmse": rmse,
        "fitted": fitted,
    }


def analyze_similar_token_repetition(
    source: PreparedCorpus | Sequence[str],
    *,
    max_dissimilarity: float = 30.0,
    max_gap: int = 100,
    fit: bool = True,
    scrambled: bool = False,
    seed: int = 2007,
    num_scrambles: int = 1,
) -> dict:
    """Executa a análise completa da Parte 2 (Figuras 3 e 4, Eq. 12) para um corpus."""
    if max_gap < 1:
        raise ValueError("max_gap deve ser >= 1")
    if num_scrambles < 1:
        raise ValueError("num_scrambles deve ser >= 1")

    tokens = _extract_token_sequences(source)
    vocab_map: dict[TokenSeq, int] = {}
    token_ids = np.empty(len(tokens), dtype=np.int32)
    for i, tok in enumerate(tokens):
        tid = vocab_map.get(tok)
        if tid is None:
            tid = len(vocab_map)
            vocab_map[tok] = tid
        token_ids[i] = tid

    vocab = list(vocab_map.keys())
    neighbors = build_similarity_neighbors(vocab, max_dissimilarity=max_dissimilarity)
    gaps = _scan_similar_gaps(token_ids, neighbors, len(vocab))
    n_values, counts, probs = _gap_distribution(gaps, max_gap)

    fit_result = None
    if fit and len(gaps) > 0 and np.any(probs > 0.0):
        try:
            fit_result = fit_similar_distribution(n_values, probs)
        except RuntimeError:
            fit_result = None

    scrambled_result = None
    if scrambled and len(token_ids) >= 2:
        rng = np.random.default_rng(seed)
        prob_accum = np.zeros(max_gap + 1, dtype=np.float64)
        total_gaps_scr = 0
        for _ in range(num_scrambles):
            perm = rng.permutation(token_ids)
            gaps_scr = _scan_similar_gaps(perm, neighbors, len(vocab))
            _, _, probs_scr = _gap_distribution(gaps_scr, max_gap)
            prob_accum += probs_scr
            total_gaps_scr += len(gaps_scr)
        probs_scr_mean = prob_accum / float(num_scrambles)
        scrambled_result = {
            "n": n_values,
            "probabilities": probs_scr_mean,
            "mean_total_gaps": total_gaps_scr / float(num_scrambles),
            "num_scrambles": num_scrambles,
            "seed": seed,
        }

    return {
        "n": n_values,
        "counts": counts,
        "probabilities": probs,
        "total_gaps": int(len(gaps)),
        "token_count": len(tokens),
        "type_count": len(vocab),
        "max_dissimilarity": float(max_dissimilarity),
        "max_gap": int(max_gap),
        "fit": fit_result,
        "scrambled": scrambled_result,
    }


def analyze_corpora_similar_repetition(
    corpora: Mapping[str, PreparedCorpus],
    *,
    max_dissimilarity: float = 30.0,
    max_gap: int = 100,
    fit_corpora: Sequence[str] = ("eva", "v101_eva", "v101_native"),
    scrambled_corpora: Sequence[str] = ("eva", "vulgate"),
    seed: int = 2007,
    num_scrambles: int = 1,
) -> dict[str, dict]:
    """Executa a análise da Parte 2 em lote para múltiplos corpora."""
    fit_set = set(fit_corpora)
    scr_set = set(scrambled_corpora)
    results: dict[str, dict] = {}
    for idx, (cid, corpus) in enumerate(corpora.items()):
        results[cid] = analyze_similar_token_repetition(
            corpus,
            max_dissimilarity=max_dissimilarity,
            max_gap=max_gap,
            fit=(cid in fit_set),
            scrambled=(cid in scr_set),
            seed=seed + idx,
            num_scrambles=num_scrambles,
        )
    return results


# ---------------------------------------------------------------------------
# Parte 3 — Distância de repetição de tokens selecionados (Fig. 5, Eq. 13, Tabela 3)
# ---------------------------------------------------------------------------


def contains_gallows_digraph(token: str) -> bool:
    """Retorna True se o token EVA contém <cΓh> com Γ em {f, k, p, t}."""
    return any(digraph in token for digraph in GALLOWS_DIGRAPHS)


EVA_SELECTION_CONDITIONS: dict[str, Callable[[str], bool]] = {
    "begins_q": lambda tok: tok.startswith("q"),
    "contains_cGh": contains_gallows_digraph,
    "contains_che": lambda tok: "che" in tok,
    "contains_she": lambda tok: "she" in tok,
    "ends_aiin": lambda tok: tok.endswith("aiin"),
}


def selected_token_gaps(
    source: PreparedCorpus | Sequence[str],
    predicate: Callable[[str], bool],
) -> np.ndarray:
    """Distância n = i_{m+1} - i_m - 1 entre ocorrências consecutivas que satisfazem predicate."""
    tokens = source.tokens if isinstance(source, PreparedCorpus) else list(source)
    indices = np.flatnonzero([predicate(tok) for tok in tokens])
    if len(indices) < 2:
        return np.empty(0, dtype=np.int64)
    return np.diff(indices) - 1


def single_geometric_model(n: np.ndarray, p: float) -> np.ndarray:
    """Distribuição geométrica simples P_n = p (1 - p)^n."""
    n_arr = np.asarray(n, dtype=np.float64)
    return p * np.power(1.0 - p, n_arr)


def eq13_model(n: np.ndarray, alpha: float, p1: float, p2: float) -> np.ndarray:
    """Mistura de duas distribuições geométricas Eq. (13) de Schinner (2007), p. 103."""
    n_arr = np.asarray(n, dtype=np.float64)
    return alpha * p1 * np.power(1.0 - p1, n_arr) + (1.0 - alpha) * p2 * np.power(1.0 - p2, n_arr)


def geometric_mixture_crossover(alpha: float, p1: float, p2: float) -> float | None:
    """Ponto de crossover x_C onde os dois termos da Eq. (13) se igualam (Tabela 3, nota 2)."""
    if not (0.0 < alpha < 1.0 and 0.0 < p2 < p1 < 1.0):
        return None
    num = math.log(((1.0 - alpha) * p2) / (alpha * p1))
    den = math.log((1.0 - p1) / (1.0 - p2))
    if den == 0.0:
        return None
    return float(num / den)


def fit_geometric_mixture(
    n_values: np.ndarray,
    probs: np.ndarray,
) -> dict:
    """Ajusta a Eq. (13) (mistura de duas geométricas) e uma geométrica simples para contraste."""
    ns = np.asarray(n_values, dtype=np.float64)
    ys = np.asarray(probs, dtype=np.float64)
    if len(ns) < 4 or not np.any(ys > 0.0):
        raise ValueError("Distribuição insuficiente para ajustar a Eq. (13)")

    # Ajuste de geométrica simples.
    p_init = float(np.clip(ys[0], 1e-4, 0.95))
    popt_single, _ = curve_fit(
        single_geometric_model,
        ns,
        ys,
        p0=[p_init],
        bounds=([1e-6], [1.0 - 1e-6]),
        maxfev=10_000,
    )
    p_single = float(popt_single[0])
    single_fitted = single_geometric_model(ns, p_single)
    single_r2, single_rmse = _r2_and_rmse(ys, single_fitted)

    # Ajuste da mistura Eq. (13) com múltiplos pontos iniciais para robustez.
    best_params: tuple[float, float, float] | None = None
    best_sse = float("inf")
    initial_guesses = [
        [0.6, min(0.9, max(p_init * 1.5, 0.15)), max(1e-3, p_init * 0.35)],
        [0.8, min(0.9, max(p_init * 1.2, 0.12)), max(1e-3, p_init * 0.2)],
        [0.5, 0.25, 0.05],
    ]
    for guess in initial_guesses:
        try:
            popt, _ = curve_fit(
                eq13_model,
                ns,
                ys,
                p0=guess,
                bounds=([1e-6, 1e-6, 1e-6], [1.0 - 1e-6, 1.0 - 1e-6, 1.0 - 1e-6]),
                maxfev=20_000,
            )
            pred = eq13_model(ns, float(popt[0]), float(popt[1]), float(popt[2]))
            sse = float(np.sum((ys - pred) ** 2))
            if sse < best_sse:
                best_sse = sse
                best_params = (float(popt[0]), float(popt[1]), float(popt[2]))
        except RuntimeError:
            continue

    if best_params is None:
        raise RuntimeError("Não foi possível convergir o ajuste da mistura Eq. (13)")

    alpha, p1, p2 = best_params
    if p1 < p2:
        alpha, p1, p2 = 1.0 - alpha, p2, p1

    fitted = eq13_model(ns, alpha, p1, p2)
    r2, rmse = _r2_and_rmse(ys, fitted)
    crossover = geometric_mixture_crossover(alpha, p1, p2)

    return {
        "alpha": alpha,
        "p1": p1,
        "p2": p2,
        "crossover": crossover,
        "r2": r2,
        "rmse": rmse,
        "fitted": fitted,
        "single_p": p_single,
        "single_r2": single_r2,
        "single_rmse": single_rmse,
        "single_fitted": single_fitted,
    }


def analyze_selected_token_repetition(
    source: PreparedCorpus | Sequence[str],
    predicate: Callable[[str], bool],
    *,
    condition_name: str = "custom",
    max_gap: int = 100,
    fit: bool = True,
    scrambled: bool = False,
    seed: int = 2007,
) -> dict:
    """Executa a análise da Parte 3 (Figura 5, Eq. 13, Tabela 3) para um critério de seleção."""
    if max_gap < 1:
        raise ValueError("max_gap deve ser >= 1")

    tokens = source.tokens if isinstance(source, PreparedCorpus) else list(source)
    mask = np.asarray([predicate(tok) for tok in tokens], dtype=bool)
    indices = np.flatnonzero(mask)
    gaps = np.diff(indices) - 1 if len(indices) >= 2 else np.empty(0, dtype=np.int64)
    n_values, counts, probs = _gap_distribution(gaps, max_gap)

    fit_result = None
    if fit and len(gaps) > 0 and np.any(probs > 0.0):
        try:
            fit_result = fit_geometric_mixture(n_values, probs)
        except (RuntimeError, ValueError):
            fit_result = None

    scrambled_result = None
    if scrambled and len(indices) >= 2:
        rng = np.random.default_rng(seed)
        perm_mask = rng.permutation(mask)
        perm_indices = np.flatnonzero(perm_mask)
        gaps_scr = np.diff(perm_indices) - 1
        _, _, probs_scr = _gap_distribution(gaps_scr, max_gap)
        scr_fit = None
        if fit and len(gaps_scr) > 0 and np.any(probs_scr > 0.0):
            try:
                scr_fit = fit_geometric_mixture(n_values, probs_scr)
            except (RuntimeError, ValueError):
                scr_fit = None
        scrambled_result = {
            "n": n_values,
            "probabilities": probs_scr,
            "total_gaps": int(len(gaps_scr)),
            "fit": scr_fit,
            "seed": seed,
        }

    return {
        "condition": condition_name,
        "label": TABLE3_SELECTED.get(condition_name, {}).get("label", condition_name),
        "n": n_values,
        "counts": counts,
        "probabilities": probs,
        "match_count": int(len(indices)),
        "match_fraction": float(len(indices) / len(tokens)) if tokens else 0.0,
        "total_gaps": int(len(gaps)),
        "token_count": len(tokens),
        "max_gap": int(max_gap),
        "fit": fit_result,
        "scrambled": scrambled_result,
    }


def analyze_eva_table3_conditions(
    eva_corpus: PreparedCorpus,
    *,
    max_gap: int = 100,
    include_scrambled: bool = True,
    seed: int = 2007,
) -> dict[str, dict]:
    """Avalia todas as 5 condições de seleção da Tabela 3 de Schinner (2007) na EVA."""
    results: dict[str, dict] = {}
    for idx, (cond_name, predicate) in enumerate(EVA_SELECTION_CONDITIONS.items()):
        results[cond_name] = analyze_selected_token_repetition(
            eva_corpus,
            predicate,
            condition_name=cond_name,
            max_gap=max_gap,
            fit=True,
            scrambled=include_scrambled,
            seed=seed + idx,
        )
    return results


def shuffle_corpus_folios(
    corpus: PreparedCorpus,
    *,
    seed: int = 2007,
    block_tokens: int = 500,
) -> PreparedCorpus:
    """Embaralha apenas a ordem dos blocos macroscópicos (fólios/capítulos), preservando o interior."""
    n = len(corpus.tokens)
    if n == 0:
        return corpus
    locs = corpus.locations
    if locs and str(locs[0]).startswith("<f") and "." in str(locs[0]):
        keys = [str(loc).split(".")[0] for loc in locs]
        group_indices: list[list[int]] = []
        cur_k: str | None = None
        cur_buf: list[int] = []
        for i, k in enumerate(keys):
            if k != cur_k:
                if cur_buf:
                    group_indices.append(cur_buf)
                cur_k = k
                cur_buf = [i]
            else:
                cur_buf.append(i)
        if cur_buf:
            group_indices.append(cur_buf)
    elif locs and ":line:" in str(locs[0]):
        keys = [str(loc).split(":line:")[0] for loc in locs]
        group_indices = []
        cur_k = None
        cur_buf = []
        for i, k in enumerate(keys):
            if k != cur_k:
                if cur_buf:
                    group_indices.append(cur_buf)
                cur_k = k
                cur_buf = [i]
            else:
                cur_buf.append(i)
        if cur_buf:
            group_indices.append(cur_buf)
    else:
        step = max(1, int(block_tokens))
        group_indices = [list(range(i, min(i + step, n))) for i in range(0, n, step)]

    rng = random.Random(int(seed))
    shuffled_groups = list(group_indices)
    rng.shuffle(shuffled_groups)
    order = [idx for grp in shuffled_groups for idx in grp]

    new_tokens = [corpus.tokens[i] for i in order]
    new_locs = [corpus.locations[i] for i in order] if len(corpus.locations) == n else list(corpus.locations)
    new_sym_toks = (
        [list(corpus.symbol_tokens[i]) for i in order]
        if corpus.symbol_tokens is not None
        else None
    )
    return PreparedCorpus(
        tokens=new_tokens,
        locations=new_locs,
        report=dict(corpus.report),
        metadata={
            **corpus.metadata,
            "folio_shuffled": True,
            "folio_shuffle_seed": int(seed),
            "folio_block_count": len(group_indices),
        },
        symbol_tokens=new_sym_toks,
    )
