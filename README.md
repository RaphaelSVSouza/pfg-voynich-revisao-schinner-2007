# Replicação e auditoria de Schinner (2007) sobre o Manuscrito Voynich

Código, notebooks e resultados (figuras e tabelas) do Projeto Final de Graduação
*Replicação, Extensão e Auditoria Metodológica das Análises Estatísticas de
Schinner (2007) sobre o Manuscrito Voynich* (Instituto de Computação, UNICAMP).

O trabalho replica as três análises de A. Schinner, "The Voynich Manuscript:
Evidence of the Hoax Hypothesis", *Cryptologia* 31(2):95–107, 2007
(<https://doi.org/10.1080/01611190601133539>):

1. caminhada aleatória sobre a codificação de 5 bits e autocorrelação dos bits;
2. distância de repetição entre tokens similares (distância de Levenshtein);
3. distância de repetição entre tokens selecionados (mistura de duas geométricas).

**Nenhum texto é distribuído aqui.** As fontes devem ser obtidas pelos links
abaixo, nas edições indicadas.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `src/pfg/` | Pipeline: leitura das fontes, pré-processamento, codificação, caminhada aleatória, autocorrelação, repetição de tokens, validação e gráficos. |
| `configs/corpora/` | Uma ficha por fonte: edição, link, caminho local esperado e formato. |
| `configs/recipes.yaml` | Receitas de pré-processamento de cada corpus (`literal` e `calibrated`). |
| `scripts/preparar_fontes.py` | Converte as fontes baixadas para os formatos que o pipeline lê. |
| `notebooks/` | Experimentos (sem saídas gravadas). |
| `results/figures/`, `results/tables/` | Figuras e tabelas geradas pelos notebooks, nas versões usadas na monografia. |
| `tests/` | Testes do pipeline. |

## Ambiente

Python 3.12 com [uv](https://docs.astral.sh/uv/):

```bash
uv sync --group dev --group notebooks
```

## Fontes

Salve cada arquivo no caminho indicado, dentro de `data/external/`.
Links acessados em 13 dez. 2026.

| Corpus | Edição usada | Onde obter | Caminho local |
|---|---|---|---|
| Voynich, EVA | Transcrição interlinear EVA 1.6e6, versão de voto majoritário (`only-m.evt`), a indicada por Schinner (Tabela 1, nota 1). J. Stolfi, G. Landini, R. Zandbergen e colaboradores. | Página da edição: <https://www.ic.unicamp.br/~stolfi/EXPORT/00-EXPORT/98-12-28-interln16e6/>. Arquivo: <https://www.ic.unicamp.br/~stolfi/EXPORT/00-EXPORT/Notes/074/Notes/645/only-m.evt.gz> (em dez. 2026, não estava mais acessível nesse endereço). | `voynich/only-m.evt.gz` |
| Voynich, v101 | Transliteração v101 de G. Claston, em IVTFF 2.0 (`GC2a-n.txt`). | <https://www.voynich.nu/data/GC2a-n.txt> (página: <https://www.voynich.nu/transcr.html>) | `voynich/GC2a-n.txt` |
| Tabelas Bitrans | `STA-v101_def.bit` (v101 → STA) e `STA-Eva_Bint.bit` (STA → EVA básica), de R. Zandbergen. | <https://www.voynich.nu/software/bitrans/STA-v101_def.bit> e <https://www.voynich.nu/software/bitrans/STA-Eva_Bint.bit> | `voynich/bitrans/` |
| Vulgata | Vulgata Clementina (1598), pacote *readaloud* do eBible (`latVUC`). | <https://ebible.org/Scriptures/latVUC_readaloud.zip> (página: <https://ebible.org/details.php?id=latVUC>) | `controls/latVUC_readaloud.zip` |
| Lutero | Lutherbibel 1912, pacote *readaloud* do eBible (`deu1912`). | <https://ebible.org/Scriptures/deu1912_readaloud.zip> (página: <https://ebible.org/details.php?id=deu1912>) | `controls/deu1912_readaloud.zip` |
| Bíblia cristã chinesa | Chinese Union Version, escrita tradicional, pacote *readaloud* do eBible (`cmn-cu89t`). Convertida para pinyin sem tons (veja *Tokenização do chinês*). | <https://ebible.org/Scriptures/cmn-cu89t_readaloud.zip> (página: <https://ebible.org/details.php?id=cmn-cu89t>) | `controls/cmn-cu89t_readaloud.zip` |
| Alice | *Alice's Adventures in Wonderland*, Project Gutenberg eBook #11 (texto simples). | <https://www.gutenberg.org/cache/epub/11/pg11.txt> (página: <https://www.gutenberg.org/ebooks/11>) | `controls/pg11.txt` |
| *Idra Rabba* | Texto aramaico da *Idra Rabba* em *Aramaic Texts for The Zohar: Pritzker Edition*, ed. Daniel C. Matt (Zohar Education Project, 2014–2018), disponível apenas para uso educacional. | <https://www.sup.org/zohar/> (seção *Aramaic*) | `controls/idra_rabba.txt` |

**Outras versões da EVA.** Os resultados foram obtidos com a EVA 1.6e6 de voto
majoritário, no formato EVMT da transcrição interlinear. A página
<https://www.voynich.nu/transcr.html> reúne outras transliterações em EVA, como
a de Zandbergen e Landini, no formato IVTFF. Elas diferem na leitura de glifos
incertos e na marcação, exigem adaptar o leitor de `src/pfg/corpora.py` e
produzem números diferentes dos publicados.

**Formato esperado da *Idra Rabba*.** Texto UTF-8 com a seção a partir da linha
de título `אדרא רבא` até o aviso de direitos autorais (`©...`). O leitor recorta
esse trecho, remove os marcadores editoriais entre colchetes (páginas e fólios)
e as citações bíblicas entre parênteses.

## Preparação

Depois de salvar as fontes:

```bash
uv run python scripts/preparar_fontes.py
```

O script converte cada pacote do eBible (`*_readaloud.zip`) em um JSON com um
registro por capítulo (`*_readaloud.json`) e descompacta `only-m.evt.gz` em
`only-m.evt`. No fim, lista as fontes que ainda faltam. As demais são lidas como
foram baixadas.

O pré-processamento de cada corpus (recorte, caixa, pontuação, números,
acentos, política para glifos incertos da EVA, pinyin) está declarado em
`configs/recipes.yaml`. Os experimentos da monografia usam a receita
`calibrated`; a receita `literal` segue ao pé da letra a descrição da Tabela 1
de Schinner.

### Tokenização do chinês

Romanizar sílaba a sílaba transforma cada sílaba em um token: o Gênesis rende
44.865 tokens e apenas 360 tipos, longe dos cerca de 34.000 tokens e 2.000 tipos
da Tabela 1 de Schinner. A receita `calibrated` (`pinyin_segmentation:
jieba_simplified`, `pinyin_max_word_length: 2`) segmenta o texto em palavras
antes de romanizar:

1. **OpenCC** (`opencc-python-reimplemented` 0.1.7, conversão `t2s`): converte o
   trecho do chinês tradicional para o simplificado, apenas para a segmentação,
   pois o dicionário do Jieba é de chinês simplificado. A conversão precisa
   preservar o número de caracteres.
2. **Jieba** (0.42.1): segmenta o trecho em palavras, com o dicionário limitado a
   palavras de até 2 caracteres Han e sem o modelo HMM. As fronteiras são
   aplicadas de volta sobre os caracteres tradicionais originais.
3. **pypinyin** (0.55.0 no `uv.lock`): lê os caracteres tradicionais originais em
   pinyin sem tons, e as sílabas de cada palavra são unidas em um único token.

O resultado tem 33.430 tokens e 2.236 tipos, com os mesmos 123.991 símbolos da
versão silábica; como os espaços não são codificados, a caminhada da Parte 1 não
muda.

## Execução

```bash
uv run pytest                    # testes; os que precisam das fontes são pulados se elas faltarem
uv run jupyter lab notebooks/    # experimentos
```

| Notebook | Experimento |
|---|---|
| `schinner_2007.ipynb` | Replicação das Partes 1, 2 e 3, das Tabelas 1 a 3 e das Figuras 1 a 5. |
| `ranking_frequencia_tabelas.ipynb` | Ensemble de tabelas por posto de frequência e separação pareada entre o Voynich e os controles. |
| `convergencia_ensemble_tabelas.ipynb` | Convergência do ensemble com o número de tabelas. |
| `sensibilidade_intervalo_ajuste.ipynb` | Sensibilidade de α ao intervalo de ajuste. |
| `sensibilidade_grade_lags.ipynb` | Grade de lags, intervalo de ajuste, estimadores e embaralhamentos estruturais. |
| `controle_comprimento_truncamento.ipynb` | Controle por truncamento de todos os corpora no mesmo comprimento. |

Os notebooks gravam suas saídas em subpastas de `results/`.

## Licença

Código sob a licença MIT (arquivo `LICENSE`). Os textos usados como fonte não
fazem parte do repositório e pertencem aos respectivos detentores de direitos.
