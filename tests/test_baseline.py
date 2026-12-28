"""Testes da regra baseline e da separação no tempo."""

from __future__ import annotations

import pandas as pd

from src.baseline import (
    avaliar_baseline,
    metricas_binarias,
    prever_regra_corte_7d,
    separar_treino_teste,
)
from src.features import montar_painel


def test_metricas_binarias_caso_conhecido():
    y = pd.Series([1, 1, 0, 0, 1])
    p = pd.Series([1, 0, 1, 0, 1])
    m = metricas_binarias(y, p)
    # VP=2, FP=1, FN=1
    assert m["precisao"] == 2 / 3
    assert m["recall"] == 2 / 3
    assert abs(m["f1"] - 2 / 3) < 1e-9
    assert m["taxa_base"] == 3 / 5
    assert m["n"] == 5
    assert m["positivos"] == 3


def test_regra_dispara_quando_houve_corte_recente(cortes_sinteticos, itens_sinteticos):
    painel = montar_painel(
        cortes_sinteticos,
        itens_sinteticos,
        data_inicio="2026-01-05",
        data_fim="2026-03-31",
    )
    pred = prever_regra_corte_7d(painel)
    # 11/jan: produto 1 teve corte em 10/jan, então a regra prevê ruptura.
    linha = painel[(painel["data"] == "2026-01-11") & (painel["produto_id"] == 1)]
    assert int(pred.loc[linha.index[0]]) == 1
    # 20/jan: o último corte do produto 1 foi em 10/jan, fora da janela de 7 dias.
    linha_longe = painel[(painel["data"] == "2026-01-20") & (painel["produto_id"] == 1)]
    assert int(pred.loc[linha_longe.index[0]]) == 0


def test_separacao_temporal_usa_os_ultimos_dias(cortes_sinteticos, itens_sinteticos):
    painel = montar_painel(
        cortes_sinteticos,
        itens_sinteticos,
        data_inicio="2026-01-05",
        data_fim="2026-03-31",
    )
    treino, teste, inicio_teste = separar_treino_teste(painel, dias_teste=30)
    assert inicio_teste == pd.Timestamp("2026-03-02")
    assert treino["data"].max() < inicio_teste
    assert teste["data"].min() >= inicio_teste
    assert teste["data"].max() == pd.Timestamp("2026-03-31")


def test_avaliacao_sintetica_devolve_metricas(cortes_sinteticos, itens_sinteticos):
    painel = montar_painel(
        cortes_sinteticos,
        itens_sinteticos,
        data_inicio="2026-01-05",
        data_fim="2026-03-31",
    )
    resultado = avaliar_baseline(painel, dias_teste=30)
    for chave in ("taxa_base", "precisao", "recall", "f1"):
        assert 0.0 <= resultado["dia"][chave] <= 1.0
        assert 0.0 <= resultado["sete_dias"][chave] <= 1.0
    assert resultado["dia"]["n"] > 0
