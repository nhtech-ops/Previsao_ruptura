"""Baseline de regras para prever ruptura (corte Sem estoque).

Regra: se o produto teve corte Sem estoque nos 7 dias anteriores, prevê corte.
A avaliação usa corte no tempo: os últimos ~3 meses ficam para teste.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.extrair import PASTA_DADOS
from src.features import montar_painel_do_cache

# Cerca de 3 meses reservados para teste.
DIAS_TESTE = 90


def prever_regra_corte_7d(painel: pd.DataFrame) -> pd.Series:
    """Prevê ruptura no dia se houve corte Sem estoque nos 7 dias anteriores."""
    return (painel["cortes_7d"] > 0).astype(int)


def metricas_binarias(y_verdadeiro: pd.Series, y_previsto: pd.Series) -> dict[str, float]:
    """Precisão, recall, F1 e taxa base (proporção de positivos)."""
    y = y_verdadeiro.astype(int)
    p = y_previsto.astype(int)
    verdadeiro_positivo = int(((y == 1) & (p == 1)).sum())
    falso_positivo = int(((y == 0) & (p == 1)).sum())
    falso_negativo = int(((y == 1) & (p == 0)).sum())

    precisao = (
        verdadeiro_positivo / (verdadeiro_positivo + falso_positivo)
        if (verdadeiro_positivo + falso_positivo)
        else 0.0
    )
    recall = (
        verdadeiro_positivo / (verdadeiro_positivo + falso_negativo)
        if (verdadeiro_positivo + falso_negativo)
        else 0.0
    )
    f1 = (
        2 * precisao * recall / (precisao + recall) if (precisao + recall) else 0.0
    )
    taxa_base = float(y.mean()) if len(y) else 0.0
    return {
        "n": int(len(y)),
        "positivos": int(y.sum()),
        "taxa_base": taxa_base,
        "precisao": precisao,
        "recall": recall,
        "f1": f1,
        "previstos_positivos": int(p.sum()),
    }


def separar_treino_teste(
    painel: pd.DataFrame, dias_teste: int = DIAS_TESTE
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Últimos `dias_teste` dias vão para teste; o restante fica no treino."""
    if painel.empty:
        raise ValueError("Painel vazio.")
    data_max = pd.Timestamp(painel["data"].max()).normalize()
    inicio_teste = data_max - pd.Timedelta(days=dias_teste - 1)
    treino = painel[painel["data"] < inicio_teste].copy()
    teste = painel[painel["data"] >= inicio_teste].copy()
    if treino.empty or teste.empty:
        raise ValueError("Não há linhas suficientes para separar treino e teste.")
    return treino, teste, inicio_teste


def avaliar_baseline(
    painel: pd.DataFrame, dias_teste: int = DIAS_TESTE
) -> dict[str, dict[str, float]]:
    """Avalia a regra no conjunto de teste, para o alvo do dia e o de 7 dias."""
    treino, teste, inicio_teste = separar_treino_teste(painel, dias_teste=dias_teste)
    pred_teste = prever_regra_corte_7d(teste)

    resultado = {
        "inicio_teste": inicio_teste,
        "n_treino": int(len(treino)),
        "n_teste": int(len(teste)),
        "dia": metricas_binarias(teste["alvo_ruptura"], pred_teste),
    }

    # O alvo de 7 dias só existe quando ainda há 7 dias à frente no painel.
    teste_7d = teste.dropna(subset=["alvo_ruptura_7d"]).copy()
    if not teste_7d.empty:
        pred_7d = prever_regra_corte_7d(teste_7d)
        resultado["sete_dias"] = metricas_binarias(teste_7d["alvo_ruptura_7d"], pred_7d)
    return resultado


def _fmt(valor: float) -> str:
    return f"{valor:.4f}"


def imprimir_resultado(resultado: dict) -> None:
    print("Baseline: corte Sem estoque nos últimos 7 dias => prevê ruptura")
    print(f"Início do teste: {pd.Timestamp(resultado['inicio_teste']).date()}")
    print(f"Linhas de treino: {resultado['n_treino']}")
    print(f"Linhas de teste:  {resultado['n_teste']}")
    print()
    print("Alvo: ruptura no mesmo dia")
    _imprimir_bloco(resultado["dia"])
    if "sete_dias" in resultado:
        print()
        print("Alvo: ruptura em algum dos próximos 7 dias (hoje incluso)")
        _imprimir_bloco(resultado["sete_dias"])


def _imprimir_bloco(bloco: dict[str, float]) -> None:
    print(f"  n            = {bloco['n']}")
    print(f"  positivos    = {bloco['positivos']}")
    print(f"  taxa_base    = {_fmt(bloco['taxa_base'])}")
    print(f"  precisao     = {_fmt(bloco['precisao'])}")
    print(f"  recall       = {_fmt(bloco['recall'])}")
    print(f"  f1           = {_fmt(bloco['f1'])}")
    print(f"  previstos_+  = {bloco['previstos_positivos']}")


def rodar_baseline(pasta: Path | None = None, dias_teste: int = DIAS_TESTE) -> dict:
    pasta = Path(pasta) if pasta is not None else PASTA_DADOS
    painel = montar_painel_do_cache(pasta=pasta)
    resultado = avaliar_baseline(painel, dias_teste=dias_teste)
    imprimir_resultado(resultado)
    return resultado


def main() -> None:
    rodar_baseline()


if __name__ == "__main__":
    main()
