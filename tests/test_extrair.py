"""Testes da extração que não precisam de banco."""

from __future__ import annotations

import pandas as pd
import pytest

from src.extrair import (
    _garantir_somente_select,
    _normalizar_url,
    carregar_tabela,
    salvar_tabela,
)


def test_url_ganha_driver_psycopg2():
    assert _normalizar_url("postgresql://u:s@host/db").startswith(
        "postgresql+psycopg2://"
    )
    assert _normalizar_url("postgres://u:s@host/db").startswith("postgresql+psycopg2://")
    ja_ok = "postgresql+psycopg2://u:s@host/db"
    assert _normalizar_url(ja_ok) == ja_ok


def test_recusa_sql_que_nao_e_select():
    _garantir_somente_select("SELECT 1")
    _garantir_somente_select("WITH x AS (SELECT 1 AS n) SELECT n FROM x")
    with pytest.raises(ValueError):
        _garantir_somente_select("DELETE FROM lacteus.m35")
    with pytest.raises(ValueError):
        _garantir_somente_select("INSERT INTO lacteus.m35 (m35_id) VALUES (1)")


def test_cache_parquet_ida_e_volta(tmp_path):
    original = pd.DataFrame({"produto_id": [1, 2], "qtd_pedida": [10.0, 4.0]})
    caminho = salvar_tabela(original, "itens", pasta=tmp_path)
    assert caminho.exists()
    lido = carregar_tabela("itens", pasta=tmp_path)
    pd.testing.assert_frame_equal(lido, original)
