"""Monta o painel diário: uma linha por produto (SKU) por dia.

O alvo é ter corte "Sem estoque" naquele dia.
As features usam só o passado (até o dia anterior), para não vazar o futuro.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from src.extrair import MOTIVO_SEM_ESTOQUE, PASTA_DADOS, carregar_tabela, salvar_tabela

# Feriados nacionais. Carnaval não entra, porque não é feriado nacional
# em todo o país da mesma forma.
FERIADOS_NACIONAIS = {
    date(2025, 1, 1),
    date(2025, 4, 18),  # Sexta-feira Santa
    date(2025, 4, 21),
    date(2025, 5, 1),
    date(2025, 9, 7),
    date(2025, 10, 12),
    date(2025, 11, 2),
    date(2025, 11, 15),
    date(2025, 11, 20),
    date(2025, 12, 25),
    date(2026, 1, 1),
    date(2026, 4, 3),  # Sexta-feira Santa
    date(2026, 4, 21),
    date(2026, 5, 1),
    date(2026, 9, 7),
    date(2026, 10, 12),
    date(2026, 11, 2),
    date(2026, 11, 15),
    date(2026, 11, 20),
    date(2026, 12, 25),
    date(2027, 1, 1),
}

COLUNAS_FEATURES = [
    "cortes_1d",
    "cortes_7d",
    "cortes_14d",
    "cortes_28d",
    "qtd_pedida_7d",
    "qtd_pedida_28d",
    "dia_semana",
    "mes",
    "feriado",
]


def _para_data(serie: pd.Series) -> pd.Series:
    return pd.to_datetime(serie).dt.normalize()


def filtrar_cortes_sem_estoque(cortes: pd.DataFrame) -> pd.DataFrame:
    """Mantém só os cortes com motivo Sem estoque.

    Aceita a coluna de texto `motivo` ou o id `motivo_id` (= 1).
    Se nenhuma das duas existir, assume que a tabela já veio filtrada.
    """
    df = cortes.copy()
    if df.empty:
        return df
    if "motivo" in df.columns:
        motivo = df["motivo"].fillna("").astype(str).str.strip().str.lower()
        df = df[motivo == MOTIVO_SEM_ESTOQUE.lower()]
    elif "motivo_id" in df.columns:
        df = df[df["motivo_id"] == 1]
    df["data"] = _para_data(df["data"])
    df["produto_id"] = df["produto_id"].astype(int)
    return df


def _agregar_cortes(cortes: pd.DataFrame) -> pd.DataFrame:
    if cortes.empty:
        return pd.DataFrame(columns=["data", "produto_id", "n_cortes"])
    if "n_cortes" in cortes.columns:
        agg = (
            cortes.groupby(["data", "produto_id"], as_index=False)["n_cortes"]
            .sum()
        )
        return agg
    return (
        cortes.groupby(["data", "produto_id"], as_index=False)
        .size()
        .rename(columns={"size": "n_cortes"})
    )


def _agregar_itens(itens: pd.DataFrame) -> pd.DataFrame:
    df = itens.copy()
    df["data"] = _para_data(df["data"])
    df["produto_id"] = df["produto_id"].astype(int)
    if "qtd_pedida" not in df.columns:
        if "qtd_original" in df.columns:
            df["qtd_pedida"] = df["qtd_original"]
        elif "qtd" in df.columns:
            df["qtd_pedida"] = df["qtd"]
        else:
            raise ValueError("A tabela de itens precisa de qtd_pedida, qtd_original ou qtd.")
    df["qtd_pedida"] = pd.to_numeric(df["qtd_pedida"], errors="coerce").fillna(0)
    return df.groupby(["data", "produto_id"], as_index=False)["qtd_pedida"].sum()


def _soma_passado(serie: pd.Series, janela: int) -> pd.Series:
    """Soma a janela olhando só para trás. O dia atual fica de fora (shift 1)."""
    return serie.shift(1).rolling(janela, min_periods=1).sum().fillna(0)


def _alvo_proximos_7_dias(serie: pd.Series) -> pd.Series:
    """1 se houver corte em algum dos 7 dias a partir de hoje (hoje incluso).

    Os últimos 6 dias do painel ficam vazios, porque ainda não há 7 dias
    de futuro para conferir o alvo.
    """
    invertida = serie.iloc[::-1]
    janela = invertida.rolling(7, min_periods=7).max()
    return janela.iloc[::-1]


def montar_painel(
    cortes: pd.DataFrame,
    itens: pd.DataFrame,
    data_inicio: str | pd.Timestamp | None = None,
    data_fim: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Gera uma linha por produto por dia, com alvo e features sem vazamento."""
    cortes_ok = filtrar_cortes_sem_estoque(cortes)
    cortes_dia = _agregar_cortes(cortes_ok)
    itens_dia = _agregar_itens(itens)

    if cortes_dia.empty and itens_dia.empty:
        raise ValueError("Não há cortes nem pedidos para montar o painel.")

    datas_cortes = cortes_dia["data"] if not cortes_dia.empty else pd.Series(dtype="datetime64[ns]")
    datas_itens = itens_dia["data"] if not itens_dia.empty else pd.Series(dtype="datetime64[ns]")

    inicio = pd.Timestamp(data_inicio) if data_inicio is not None else (
        datas_cortes.min() if not datas_cortes.empty else datas_itens.min()
    )
    fim = pd.Timestamp(data_fim) if data_fim is not None else max(
        d for d in [datas_cortes.max() if not datas_cortes.empty else None,
                    datas_itens.max() if not datas_itens.empty else None]
        if d is not None
    )
    inicio = pd.Timestamp(inicio).normalize()
    fim = pd.Timestamp(fim).normalize()

    # 28 dias extras no começo só para calcular as janelas; depois são descartados.
    inicio_historico = inicio - pd.Timedelta(days=28)
    calendario = pd.date_range(inicio_historico, fim, freq="D")

    produtos = pd.Index(
        sorted(
            set(itens_dia.loc[itens_dia["data"].between(inicio_historico, fim), "produto_id"])
            | set(cortes_dia.loc[cortes_dia["data"].between(inicio_historico, fim), "produto_id"])
        )
    )
    if len(produtos) == 0:
        raise ValueError("Nenhum produto encontrado no intervalo do painel.")

    painel = pd.MultiIndex.from_product(
        [produtos, calendario], names=["produto_id", "data"]
    ).to_frame(index=False)

    painel = painel.merge(cortes_dia, on=["produto_id", "data"], how="left")
    painel = painel.merge(itens_dia, on=["produto_id", "data"], how="left")
    painel["n_cortes"] = painel["n_cortes"].fillna(0).astype(int)
    painel["qtd_pedida"] = painel["qtd_pedida"].fillna(0.0)
    painel["alvo_ruptura"] = (painel["n_cortes"] > 0).astype(int)

    partes = []
    for _, grupo in painel.groupby("produto_id", sort=False):
        grupo = grupo.sort_values("data").copy()
        grupo["cortes_1d"] = _soma_passado(grupo["n_cortes"], 1)
        grupo["cortes_7d"] = _soma_passado(grupo["n_cortes"], 7)
        grupo["cortes_14d"] = _soma_passado(grupo["n_cortes"], 14)
        grupo["cortes_28d"] = _soma_passado(grupo["n_cortes"], 28)
        grupo["qtd_pedida_7d"] = _soma_passado(grupo["qtd_pedida"], 7)
        grupo["qtd_pedida_28d"] = _soma_passado(grupo["qtd_pedida"], 28)
        grupo["alvo_ruptura_7d"] = _alvo_proximos_7_dias(grupo["alvo_ruptura"])
        partes.append(grupo)

    painel = pd.concat(partes, ignore_index=True)
    painel["dia_semana"] = painel["data"].dt.day_of_week  # 0 = segunda
    painel["mes"] = painel["data"].dt.month
    painel["feriado"] = painel["data"].dt.date.map(lambda d: int(d in FERIADOS_NACIONAIS))

    # Descarta o aquecimento e ordena para leitura.
    painel = painel[painel["data"] >= inicio].copy()
    painel = painel.sort_values(["data", "produto_id"]).reset_index(drop=True)

    colunas = [
        "data",
        "produto_id",
        "n_cortes",
        "qtd_pedida",
        "alvo_ruptura",
        "alvo_ruptura_7d",
        *COLUNAS_FEATURES,
    ]
    return painel[colunas]


def montar_painel_do_cache(
    pasta: Path | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> pd.DataFrame:
    """Lê cortes e itens do cache em data/ e monta o painel."""
    pasta = Path(pasta) if pasta is not None else PASTA_DADOS
    cortes = carregar_tabela("cortes", pasta=pasta)
    itens = carregar_tabela("itens", pasta=pasta)
    painel = montar_painel(cortes, itens, data_inicio=data_inicio, data_fim=data_fim)
    salvar_tabela(painel, "painel_diario", pasta=pasta)
    return painel


def main() -> None:
    painel = montar_painel_do_cache()
    print(f"Painel: {len(painel)} linhas, {painel['produto_id'].nunique()} produtos")
    print(f"Período: {painel['data'].min().date()} a {painel['data'].max().date()}")
    print(f"Dias com ruptura: {int(painel['alvo_ruptura'].sum())}")


if __name__ == "__main__":
    main()
