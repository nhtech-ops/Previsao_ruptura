"""Extrai os dados do banco (somente leitura) e salva em data/.

A conexão vem da variável de ambiente NH_BANCO_URL.
Nada é escrito no banco: este módulo só executa SELECT.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

# Pasta data/ na raiz do repositório (está no .gitignore).
RAIZ = Path(__file__).resolve().parents[1]
PASTA_DADOS = RAIZ / "data"

# Motivo de corte que define a ruptura de fábrica.
MOTIVO_SEM_ESTOQUE = "Sem estoque"
MOTIVO_SEM_ESTOQUE_ID = 1

# Pedidos um pouco antes do primeiro corte "Sem estoque" (2025-08-06),
# para as janelas de 28 dias já terem histórico.
DATA_INICIO_PADRAO = "2025-07-01"

# Palavras que não podem aparecer numa consulta deste projeto.
_SQL_PROIBIDO = re.compile(
    r"\b(insert|update|delete|drop|alter|truncate|create|grant|revoke|copy|merge)\b",
    re.IGNORECASE,
)


def carregar_url() -> str:
    """Lê NH_BANCO_URL do ambiente (ou do arquivo .env)."""
    load_dotenv(RAIZ / ".env")
    url = os.environ.get("NH_BANCO_URL", "").strip()
    if not url:
        raise RuntimeError(
            "Defina NH_BANCO_URL no arquivo .env. Veja o exemplo em .env.example."
        )
    return _normalizar_url(url)


def _normalizar_url(url: str) -> str:
    """Garante o driver psycopg2, que está no requirements.txt.

    O SQLAlchemy 2 usa psycopg (v3) quando a URL começa com postgresql://.
    Aqui o projeto usa psycopg2-binary, então ajustamos o prefixo.
    """
    if url.startswith("postgresql://"):
        return "postgresql+psycopg2://" + url[len("postgresql://") :]
    if url.startswith("postgres://"):
        return "postgresql+psycopg2://" + url[len("postgres://") :]
    return url


def conectar(url: str | None = None) -> Engine:
    """Abre a conexão com o Postgres. Não altera search_path nem escreve nada."""
    return create_engine(url or carregar_url())


def _validar_data(data_inicio: str) -> str:
    """Aceita só datas no formato AAAA-MM-DD, para a SQL não receber texto livre."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", data_inicio):
        raise ValueError("data_inicio deve estar no formato AAAA-MM-DD.")
    return data_inicio


def _garantir_somente_select(sql: str) -> None:
    """Recusa qualquer comando que não seja leitura."""
    texto = sql.strip().lstrip("(").lower()
    if not (texto.startswith("select") or texto.startswith("with")):
        raise ValueError("Somente consultas SELECT são permitidas.")
    if _SQL_PROIBIDO.search(sql):
        raise ValueError("A consulta contém um comando que não é SELECT.")


def ler_sql(engine: Engine, sql: str) -> pd.DataFrame:
    """Executa um SELECT e devolve um DataFrame."""
    _garantir_somente_select(sql)
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn)


def extrair_motivos(engine: Engine) -> pd.DataFrame:
    """Cadastro de motivos de corte (lacteus.a50)."""
    sql = """
        SELECT
            a50_id AS motivo_id,
            TRIM(a50_desc) AS motivo
        FROM lacteus.a50
        ORDER BY a50_id
    """
    return ler_sql(engine, sql)


def extrair_produtos(engine: Engine) -> pd.DataFrame:
    """Cadastro de produtos. O código SKU (e02_sku) está vazio no banco,
    então o identificador usado no painel é o id interno (e02_id).
    """
    sql = """
        SELECT
            e02_id AS produto_id,
            TRIM(e02_desc) AS descricao,
            NULLIF(TRIM(e02_sku), '') AS sku
        FROM lacteus.e02
        WHERE COALESCE(e02_deleted, false) = false
    """
    return ler_sql(engine, sql)


def extrair_cortes(engine: Engine, data_inicio: str = DATA_INICIO_PADRAO) -> pd.DataFrame:
    """Cortes de pedido (lacteus.m35) com data do pedido e motivo.

    A tabela m35 não tem data nem texto do motivo:
    - a data vem de m06.m06_dtemissao
    - o motivo vem de a50, ligado por m35_id_a50
    """
    data_inicio = _validar_data(data_inicio)
    sql = f"""
        SELECT
            m35.m35_id AS corte_id,
            m35.m35_id_m06 AS pedido_id,
            m35.m35_id_e02 AS produto_id,
            m35.m35_id_a50 AS motivo_id,
            TRIM(a50.a50_desc) AS motivo,
            m06.m06_dtemissao AS data,
            TRIM(m06.m06_status) AS pedido_status,
            m35.m35_qtd_orig AS qtd_orig,
            m35.m35_qtd_residual AS qtd_residual
        FROM lacteus.m35 AS m35
        JOIN lacteus.m06 AS m06
            ON m06.m06_id = m35.m35_id_m06
        LEFT JOIN lacteus.a50 AS a50
            ON a50.a50_id = m35.m35_id_a50
        WHERE COALESCE(m35.m35_deleted, false) = false
          AND COALESCE(m06.m06_deleted, false) = false
          AND m06.m06_dtemissao >= DATE '{data_inicio}'
        ORDER BY m06.m06_dtemissao, m35.m35_id
    """
    return ler_sql(engine, sql)


def extrair_pedidos(engine: Engine, data_inicio: str = DATA_INICIO_PADRAO) -> pd.DataFrame:
    """Cabeçalho dos pedidos (lacteus.m06)."""
    data_inicio = _validar_data(data_inicio)
    sql = f"""
        SELECT
            m06_id AS pedido_id,
            m06_dtemissao AS data,
            m06_dtlanc AS data_lancamento,
            TRIM(m06_status) AS status
        FROM lacteus.m06
        WHERE COALESCE(m06_deleted, false) = false
          AND m06_dtemissao >= DATE '{data_inicio}'
        ORDER BY m06_dtemissao, m06_id
    """
    return ler_sql(engine, sql)


def extrair_itens(engine: Engine, data_inicio: str = DATA_INICIO_PADRAO) -> pd.DataFrame:
    """Itens dos pedidos (lacteus.m07).

    qtd_pedida usa a quantidade original (m07_orig_qtd), porque a quantidade
    atual pode já ter sido reduzida pelo corte.
    """
    data_inicio = _validar_data(data_inicio)
    sql = f"""
        SELECT
            m07.m07_id AS item_id,
            m07.m07_id_m06 AS pedido_id,
            m07.m07_id_e02 AS produto_id,
            m06.m06_dtemissao AS data,
            TRIM(m06.m06_status) AS pedido_status,
            m07.m07_qtd AS qtd,
            COALESCE(m07.m07_orig_qtd, m07.m07_qtd) AS qtd_pedida
        FROM lacteus.m07 AS m07
        JOIN lacteus.m06 AS m06
            ON m06.m06_id = m07.m07_id_m06
        WHERE COALESCE(m07.m07_deleted, false) = false
          AND COALESCE(m06.m06_deleted, false) = false
          AND m06.m06_dtemissao >= DATE '{data_inicio}'
        ORDER BY m06.m06_dtemissao, m07.m07_id
    """
    return ler_sql(engine, sql)


def extrair_estoque_atual(engine: Engine) -> pd.DataFrame:
    """Saldo atual de estoque (lacteus.e03).

    A maior parte das linhas vem com e03_data nula. Não há histórico diário
    confiável nesta tabela; ela entra no cache para uso futuro.
    """
    sql = """
        SELECT
            e03_id AS estoque_id,
            e03_id_e02 AS produto_id,
            e03_id_e00 AS deposito_id,
            e03_data AS data,
            e03_sldqtd AS saldo_qtd,
            e03_sldpes AS saldo_peso
        FROM lacteus.e03
        WHERE COALESCE(e03_deleted, false) = false
    """
    return ler_sql(engine, sql)


def extrair_estoque_historico(engine: Engine) -> pd.DataFrame:
    """Histórico de estoque (lacteus.e04). A série parou em 2026-10-04
    e não tem um ponto por dia.
    """
    sql = """
        SELECT
            e04_id AS estoque_id,
            e04_id_e02 AS produto_id,
            e04_id_e00 AS deposito_id,
            e04_data AS data,
            e04_sldqtd AS saldo_qtd,
            e04_sldpes AS saldo_peso
        FROM lacteus.e04
        WHERE COALESCE(e04_deleted, false) = false
        ORDER BY e04_data, e04_id
    """
    return ler_sql(engine, sql)


def salvar_tabela(df: pd.DataFrame, nome: str, pasta: Path | None = None) -> Path:
    """Salva em parquet. Se o pyarrow falhar, grava CSV."""
    destino = Path(pasta) if pasta is not None else PASTA_DADOS
    destino.mkdir(parents=True, exist_ok=True)
    caminho_parquet = destino / f"{nome}.parquet"
    try:
        df.to_parquet(caminho_parquet, index=False)
        return caminho_parquet
    except (ImportError, ValueError):
        caminho_csv = destino / f"{nome}.csv"
        df.to_csv(caminho_csv, index=False)
        return caminho_csv


def carregar_tabela(nome: str, pasta: Path | None = None) -> pd.DataFrame:
    """Lê o cache local (parquet ou csv)."""
    origem = Path(pasta) if pasta is not None else PASTA_DADOS
    parquet = origem / f"{nome}.parquet"
    csv = origem / f"{nome}.csv"
    if parquet.exists():
        return pd.read_parquet(parquet)
    if csv.exists():
        return pd.read_csv(csv)
    raise FileNotFoundError(
        f"Não achei {nome}.parquet nem {nome}.csv em {origem}. "
        "Rode antes: python -m src.extrair"
    )


def extrair_tudo(
    engine: Engine | None = None,
    pasta: Path | None = None,
    data_inicio: str = DATA_INICIO_PADRAO,
) -> dict[str, Path]:
    """Puxa as tabelas usadas no PR 1 e grava o cache em data/."""
    engine = engine or conectar()
    tabelas = {
        "motivos": extrair_motivos(engine),
        "produtos": extrair_produtos(engine),
        "cortes": extrair_cortes(engine, data_inicio=data_inicio),
        "pedidos": extrair_pedidos(engine, data_inicio=data_inicio),
        "itens": extrair_itens(engine, data_inicio=data_inicio),
        "estoque_atual": extrair_estoque_atual(engine),
        "estoque_historico": extrair_estoque_historico(engine),
    }
    caminhos = {}
    for nome, df in tabelas.items():
        caminhos[nome] = salvar_tabela(df, nome, pasta=pasta)
        print(f"{nome}: {len(df)} linhas -> {caminhos[nome]}")
    return caminhos


def main() -> None:
    extrair_tudo()


if __name__ == "__main__":
    main()
