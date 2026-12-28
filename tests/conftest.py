"""Dados sintéticos pequenos para os testes rodarem sem banco."""

from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def cortes_sinteticos() -> pd.DataFrame:
    """Dois produtos, alguns cortes Sem estoque e um corte de outro motivo."""
    return pd.DataFrame(
        {
            "data": [
                "2026-01-05",
                "2026-01-10",
                "2026-01-20",
                "2026-02-01",
                "2026-03-15",
                "2026-03-16",
            ],
            "produto_id": [1, 1, 2, 1, 1, 2],
            "motivo": [
                "Sem estoque",
                "Sem estoque",
                "Sem estoque",
                "Pedido Dividido",
                "Sem estoque",
                "Sem estoque",
            ],
        }
    )


@pytest.fixture
def itens_sinteticos() -> pd.DataFrame:
    """Pedidos esparsos dos mesmos produtos, de janeiro a março de 2026."""
    datas = pd.date_range("2026-01-01", "2026-03-31", freq="D")
    linhas = []
    for data in datas:
        # Produto 1 pede quase todo dia; produto 2 pede dia sim, dia não.
        linhas.append({"data": data, "produto_id": 1, "qtd_pedida": 10})
        if data.day % 2 == 0:
            linhas.append({"data": data, "produto_id": 2, "qtd_pedida": 4})
    return pd.DataFrame(linhas)
