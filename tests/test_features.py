"""Testes do painel diário e da ausência de vazamento."""

from __future__ import annotations

import pandas as pd

from src.features import montar_painel


def test_painel_tem_uma_linha_por_sku_por_dia(cortes_sinteticos, itens_sinteticos):
    painel = montar_painel(
        cortes_sinteticos,
        itens_sinteticos,
        data_inicio="2026-01-05",
        data_fim="2026-03-31",
    )
    n_dias = painel["data"].nunique()
    n_produtos = painel["produto_id"].nunique()
    assert n_produtos == 2
    assert len(painel) == n_dias * n_produtos
    assert painel.duplicated(["data", "produto_id"]).sum() == 0


def test_alvo_ignora_corte_de_outro_motivo(cortes_sinteticos, itens_sinteticos):
    painel = montar_painel(
        cortes_sinteticos,
        itens_sinteticos,
        data_inicio="2026-01-05",
        data_fim="2026-03-31",
    )
    # 2026-02-01 teve só "Pedido Dividido" no produto 1: não é ruptura.
    linha = painel[(painel["data"] == "2026-02-01") & (painel["produto_id"] == 1)].iloc[0]
    assert linha["alvo_ruptura"] == 0
    assert linha["n_cortes"] == 0


def test_features_nao_usam_o_dia_atual(cortes_sinteticos, itens_sinteticos):
    painel = montar_painel(
        cortes_sinteticos,
        itens_sinteticos,
        data_inicio="2026-01-05",
        data_fim="2026-03-31",
    )
    # Corte do produto 1 em 2026-01-10. No próprio dia, cortes_1d ainda é 0.
    no_dia = painel[(painel["data"] == "2026-01-10") & (painel["produto_id"] == 1)].iloc[0]
    dia_seguinte = painel[
        (painel["data"] == "2026-01-11") & (painel["produto_id"] == 1)
    ].iloc[0]
    assert no_dia["alvo_ruptura"] == 1
    assert no_dia["cortes_1d"] == 0
    assert dia_seguinte["cortes_1d"] == 1
    assert dia_seguinte["cortes_7d"] >= 1


def test_quantidade_pedida_tambem_olha_so_o_passado(cortes_sinteticos, itens_sinteticos):
    painel = montar_painel(
        cortes_sinteticos,
        itens_sinteticos,
        data_inicio="2026-01-05",
        data_fim="2026-01-12",
    )
    linha = painel[(painel["data"] == "2026-01-08") & (painel["produto_id"] == 1)].iloc[0]
    # Produto 1 pede 10 por dia. Em 7 dias anteriores: 70. O dia 8 não entra.
    assert linha["qtd_pedida"] == 10
    assert linha["qtd_pedida_7d"] == 70


def test_alvo_7_dias_marca_a_janela_futura(cortes_sinteticos, itens_sinteticos):
    painel = montar_painel(
        cortes_sinteticos,
        itens_sinteticos,
        data_inicio="2026-01-05",
        data_fim="2026-03-31",
    )
    # Corte do produto 1 em 10/jan. A janela de 7 dias pega de 04/jan a 10/jan,
    # mas o painel começa em 05/jan.
    dia_5 = painel[(painel["data"] == "2026-01-05") & (painel["produto_id"] == 1)].iloc[0]
    dia_11 = painel[(painel["data"] == "2026-01-11") & (painel["produto_id"] == 1)].iloc[0]
    assert dia_5["alvo_ruptura_7d"] == 1
    # 11 a 17/jan: o próximo corte do produto 1 no sintético é 15/mar.
    assert dia_11["alvo_ruptura_7d"] == 0

    # Os últimos 6 dias não têm janela completa.
    ultimos = painel[painel["data"] > "2026-03-25"]
    assert ultimos["alvo_ruptura_7d"].isna().all()


def test_feriado_e_calendario(cortes_sinteticos, itens_sinteticos):
    painel = montar_painel(
        cortes_sinteticos,
        itens_sinteticos,
        data_inicio="2026-01-01",
        data_fim="2026-01-07",
    )
    ano_novo = painel[painel["data"] == "2026-01-01"].iloc[0]
    dia_comum = painel[painel["data"] == "2026-01-02"].iloc[0]
    assert ano_novo["feriado"] == 1
    assert dia_comum["feriado"] == 0
    assert ano_novo["mes"] == 1
    # 2026-01-01 foi uma quinta-feira (dayofweek=3).
    assert ano_novo["dia_semana"] == 3
