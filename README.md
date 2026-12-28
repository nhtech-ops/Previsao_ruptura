# Previsão de ruptura — Laticínio Novo Horizonte

Este repositório prevê **ruptura de fábrica**: quando um item do pedido é cortado com o motivo **Sem estoque**.

O objetivo é dizer, para cada produto (SKU) e cada dia, se deve haver esse corte.

**PR 1 (este):** extração dos dados, painel diário por SKU e uma regra simples de baseline.  
Ainda **não** há modelo de machine learning e **nada é gravado** em banco.

## O que é ruptura aqui

- Tabela de cortes: `lacteus.m35`
- Motivo: `lacteus.a50`, ligado por `m35_id_a50`
- **Sem estoque** = `a50_id = 1` (cerca de 1.830 cortes entre 2025-08-06 e 2026-12-28)
- A data do corte vem do pedido: `lacteus.m06.m06_dtemissao`
- O produto é o id interno `e02_id` (`m35_id_e02` / `m07_id_e02`). O campo `e02_sku` está vazio no banco.

Observação importante: `m06_status = '03'` **não** marca ruptura. Esse status aparece na maior parte dos pedidos. O rótulo usado neste projeto é o corte com motivo Sem estoque.

Outras tabelas lidas (somente SELECT):

- `lacteus.m06` / `lacteus.m07`: pedidos e itens
- `lacteus.e03`: saldo de estoque atual (a maior parte das linhas vem sem data)
- `lacteus.e04`: histórico de estoque (parou em 2026-10-04 e não é diário)

O estoque é extraído e fica em `data/`, mas o baseline deste PR **não** usa estoque. Sem histórico diário completo, usar o saldo de hoje vazaria informação.

## Setup

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
copy .env.example .env   # Windows
# cp .env.example .env   # Linux / macOS
```

Abra o `.env` e coloque a URL do banco em `NH_BANCO_URL`.  
O `.env` e a pasta `data/` não entram no git.

## Como extrair os dados

```bash
python -m src.extrair
```

Isso lê o schema `lacteus` e grava arquivos em `data/` (`cortes`, `pedidos`, `itens`, estoque, produtos e motivos).  
Só há consultas `SELECT`.

## Como montar o painel e rodar o baseline

```bash
python -m src.features
python -m src.baseline
```

O painel tem uma linha por produto por dia, com:

- alvo do dia: houve corte Sem estoque?
- alvo de 7 dias: houve corte Sem estoque em algum dos próximos 7 dias (hoje incluso)?
- features só com o passado: cortes nos últimos 1/7/14/28 dias, quantidade pedida nos últimos 7/28 dias, dia da semana, mês e feriado nacional

A regra do baseline:

> se o produto teve corte Sem estoque nos 7 dias **anteriores**, prevê ruptura

A avaliação separa o tempo: os últimos 90 dias ficam para teste. O programa imprime precisão, recall, F1 e a taxa base (quantos dias realmente tiveram ruptura).

## Testes

Os testes usam um conjunto pequeno e sintético. Não precisam de banco:

```bash
pytest
```

## Próximos passos

- **PR 2:** modelo LightGBM em cima deste painel, ainda com avaliação no tempo
- **Depois:** `prever.py` gravando em `public.fabrica_previsoes` no projeto Supabase `kxufnohmtjjckblvequv`, e uma tabela de snapshot diário de estoque  
  Isso **não** faz parte deste PR.
