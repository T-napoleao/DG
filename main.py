import io
import os
import json
import logging
from decimal import Decimal
from datetime import date
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse, parse_qsl, urlencode, urlunparse

import pandas as pd
import psycopg
from psycopg.rows import dict_row
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.templating import Jinja2Templates
from jinja2 import Environment, FileSystemLoader, select_autoescape
from pydantic import BaseModel
from google import genai
from google.genai import types

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("financeiro")

# ==============================================================================
# 1. CONFIGURAÇÃO DO BANCO DE DADOS (SUPABASE TRANSACTION POOLER + PSYCOPG3)
# ==============================================================================
RAW_DATABASE_URL = os.getenv("DATABASE_URL")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not RAW_DATABASE_URL:
    raise RuntimeError("A variável de ambiente DATABASE_URL não está configurada.")


def build_psycopg_conninfo(raw_url: str) -> str:
    url = raw_url.strip()
    if url.startswith("postgresql+psycopg://"):
        url = url.replace("postgresql+psycopg://", "postgresql://", 1)
    elif url.startswith("postgresql+psycopg2://"):
        url = url.replace("postgresql+psycopg2://", "postgresql://", 1)
    elif url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)

    parsed = urlparse(url)
    query_params = dict(parse_qsl(parsed.query))
    query_params.setdefault("sslmode", "require")
    new_query = urlencode(query_params)
    return urlunparse(parsed._replace(query=new_query))


PG_CONNINFO = build_psycopg_conninfo(RAW_DATABASE_URL)

ai_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"

app = FastAPI(title="Gestão Financeira Pessoal")

jinja_env = Environment(
    loader=FileSystemLoader(str(TEMPLATES_DIR)),
    autoescape=select_autoescape(["html", "xml"]),
    cache_size=0,
)
templates = Jinja2Templates(env=jinja_env)

MESES_MAP = {
    "janeiro": 1, "fevereiro": 2, "março": 3, "marco": 3, "abril": 4,
    "maio": 5, "junho": 6, "julho": 7, "agosto": 8,
    "setembro": 9, "outubro": 10, "novembro": 11, "dezembro": 12,
}

CAT_NORMALIZE = {
    "bee": "Beer",
    "Alimentação": "Despesas Alimentação",
    "Combústivel": "Combustível",
    "Farmacia": "Farmácia",
    "Veiculo": "Veículo",
    "Manutenção Veiculo": "Manutenção Veículo",
    "São Tome das Letras": "Viagens",
    "Brotas": "Viagens",
    "Ano Novo": "Viagens",
    "Escola": "Educação",
    "Saúde": "Farmácia",
    "Casa": "Conta de Casa",
    "Despesas Casa": "Conta de Casa",
    "Locomoção": "Combustível",
    "Trabalho": "Diversos",
    "Master Café": "Diversos",
    "Grão Santo": "Lanche",
}


def parse_valor_br(v) -> float:
    if isinstance(v, (int, float, Decimal)):
        return float(v)
    s = (
        str(v)
        .replace("R$", "")
        .replace("\xa0", "")
        .replace(" ", "")
        .replace(".", "")
        .replace(",", ".")
    )
    return float(s)


def normalize_row(row: dict) -> dict:
    clean = {}
    for k, v in row.items():
        if isinstance(v, Decimal):
            clean[str(k)] = float(v)
        elif isinstance(v, date):
            clean[str(k)] = v.isoformat()
        else:
            clean[str(k)] = v
    return clean


def query_all(sql: str, params: tuple = ()) -> list[dict]:
    with psycopg.connect(PG_CONNINFO, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
            return [normalize_row(r) for r in rows]


def execute_sql(sql: str, params: tuple = ()) -> None:
    with psycopg.connect(PG_CONNINFO) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
        conn.commit()


def garantir_estrutura_banco():
    ddl = """
    CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

    CREATE TABLE IF NOT EXISTS contas (
        id SERIAL PRIMARY KEY,
        nome VARCHAR(50) UNIQUE NOT NULL,
        tipo VARCHAR(20) NOT NULL CHECK (tipo IN ('cartao_credito', 'conta_corrente')),
        fonte_pagamento_padrao VARCHAR(20) NOT NULL CHECK (fonte_pagamento_padrao IN ('pagamento', 'vale')),
        dia_vencimento INT DEFAULT 10,
        cor_hex VARCHAR(7) DEFAULT '#2563EB',
        ativo BOOLEAN DEFAULT TRUE,
        criado_em TIMESTAMPTZ DEFAULT NOW()
    );

    INSERT INTO contas (nome, tipo, fonte_pagamento_padrao, dia_vencimento, cor_hex) VALUES
        ('Itau', 'cartao_credito', 'pagamento', 10, '#EC7000'),
        ('Bradesco', 'cartao_credito', 'pagamento', 10, '#CC092F'),
        ('Atacadão', 'cartao_credito', 'vale', 15, '#005CA9'),
        ('Magazini', 'cartao_credito', 'pagamento', 10, '#0086FF'),
        ('Conta', 'conta_corrente', 'pagamento', 5, '#16A34A')
    ON CONFLICT (nome) DO NOTHING;

    CREATE TABLE IF NOT EXISTS categorias (
        id SERIAL PRIMARY KEY,
        nome VARCHAR(80) UNIQUE NOT NULL,
        grupo VARCHAR(40) NOT NULL,
        teto_mensal NUMERIC(12, 2) DEFAULT 0.00,
        ativo BOOLEAN DEFAULT TRUE
    );

    INSERT INTO categorias (nome, grupo, teto_mensal) VALUES
        ('Despesas Alimentação', 'Essencial', 2800.00),
        ('Veículo', 'Fixos', 1650.00),
        ('Manutenção Veículo', 'Transporte', 400.00),
        ('Combustível', 'Transporte', 500.00),
        ('Conta de Casa', 'Essencial', 500.00),
        ('Manutenção Casa', 'Essencial', 300.00),
        ('Produtos Casa', 'Essencial', 250.00),
        ('Lanche', 'Estilo de Vida', 700.00),
        ('Beer', 'Estilo de Vida', 250.00),
        ('Churrasco', 'Estilo de Vida', 250.00),
        ('Lazer', 'Estilo de Vida', 600.00),
        ('Vestimento', 'Estilo de Vida', 350.00),
        ('Pessoal', 'Estilo de Vida', 300.00),
        ('Farmácia', 'Saúde', 250.00),
        ('Pet', 'Essencial', 200.00),
        ('Educação', 'Essencial', 400.00),
        ('Clube', 'Estilo de Vida', 200.00),
        ('Acerto', 'Outros', 350.00),
        ('Viagens', 'Estilo de Vida', 500.00),
        ('Diversos', 'Outros', 200.00)
    ON CONFLICT (nome) DO NOTHING;

    CREATE TABLE IF NOT EXISTS receitas_mensais (
        id SERIAL PRIMARY KEY,
        ano INT NOT NULL,
        mes INT NOT NULL CHECK (mes BETWEEN 1 AND 12),
        valor_pagamento NUMERIC(12, 2) NOT NULL DEFAULT 0.00,
        valor_vale NUMERIC(12, 2) NOT NULL DEFAULT 0.00,
        valor_adicional NUMERIC(12, 2) NOT NULL DEFAULT 0.00,
        observacao TEXT,
        atualizado_em TIMESTAMPTZ DEFAULT NOW(),
        UNIQUE (ano, mes)
    );

    ALTER TABLE receitas_mensais
    ADD COLUMN IF NOT EXISTS valor_adicional NUMERIC(12, 2) NOT NULL DEFAULT 0.00;

    CREATE TABLE IF NOT EXISTS despesas (
        id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
        ano_vencimento INT NOT NULL,
        mes_vencimento INT NOT NULL CHECK (mes_vencimento BETWEEN 1 AND 12),
        data_compra DATE NOT NULL DEFAULT CURRENT_DATE,
        conta_id INT NOT NULL REFERENCES contas(id),
        categoria_id INT NOT NULL REFERENCES categorias(id),
        descricao VARCHAR(200) NOT NULL,
        valor NUMERIC(12, 2) NOT NULL CHECK (valor > 0),
        parcela_atual INT DEFAULT 1,
        total_parcelas INT DEFAULT 1,
        fonte_pagamento_override VARCHAR(20) CHECK (fonte_pagamento_override IN ('pagamento', 'vale')),
        origem_lancamento VARCHAR(20) DEFAULT 'manual' CHECK (origem_lancamento IN ('manual', 'texto_ia', 'audio_ia', 'importacao')),
        criado_em TIMESTAMPTZ DEFAULT NOW()
    );
    """
    with psycopg.connect(PG_CONNINFO) as conn:
        with conn.cursor() as cur:
            cur.execute(ddl)
        conn.commit()


@app.on_event("startup")
def on_startup():
    try:
        garantir_estrutura_banco()
        logger.info("Banco de dados verificado/inicializado com sucesso.")
    except Exception as exc:
        logger.exception("Falha ao inicializar estrutura do banco no startup: %s", exc)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Erro não tratado em %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": f"Erro interno: {str(exc)}"},
    )


# ==============================================================================
# 2. SCHEMAS PYDANTIC
# ==============================================================================
class DespesaInput(BaseModel):
    data_compra: date
    ano_vencimento: int
    mes_vencimento: int
    conta_id: int
    categoria_id: int
    descricao: str
    valor: float
    total_parcelas: int = 1
    fonte_pagamento_override: Optional[str] = None
    origem_lancamento: str = "manual"


class ReceitaInput(BaseModel):
    ano: int
    mes: int
    valor_pagamento: float
    valor_vale: float
    valor_adicional: float = 0.0


class RegraContaInput(BaseModel):
    conta_id: int
    fonte_pagamento_padrao: str


# ==============================================================================
# 3. INTERPRETAÇÃO POR TEXTO OU ÁUDIO (GEMINI)
# ==============================================================================
def extrair_despesa_com_ia(
    texto: Optional[str] = None,
    audio_bytes: Optional[bytes] = None,
    mime_type: str = "audio/webm",
) -> dict:
    if not ai_client:
        raise HTTPException(500, "A variável GEMINI_API_KEY não está configurada no Render.")

    hoje = date.today().isoformat()
    prompt = f"""
    Você é um assistente financeiro pessoal. Hoje é {hoje}.
    Extraia os dados do gasto informado pelo usuário e retorne APENAS um JSON válido com as chaves:
    - "descricao": string curta e capitalizada (ex: "Assaí", "Padaria Pão de Açúcar", "Posto Shell")
    - "valor": float (valor total da compra ou da parcela conforme dito)
    - "valor_eh_parcela": boolean (true se o usuário disse "3 parcelas de 100", false se disse "300 em 3x")
    - "total_parcelas": int (padrão 1)
    - "conta": string exata entre ["Itau", "Bradesco", "Atacadão", "Magazini", "Conta"] (se não falar, assuma "Itau")
    - "categoria": string exata entre ["Despesas Alimentação", "Veículo", "Manutenção Veículo", "Combustível", "Conta de Casa", "Manutenção Casa", "Produtos Casa", "Lanche", "Beer", "Churrasco", "Lazer", "Vestimento", "Pessoal", "Farmácia", "Pet", "Educação", "Clube", "Acerto", "Viagens", "Diversos"]
    - "data_compra": string YYYY-MM-DD (padrão "{hoje}")
    - "mes_vencimento": int (1 a 12; se cartão de crédito após o dia 15, geralmente mês seguinte)
    - "ano_vencimento": int (ex: 2026)
    """

    contents = [prompt]
    if texto:
        contents.append(f"Texto do usuário: {texto}")
    if audio_bytes:
        contents.append(types.Part.from_bytes(data=audio_bytes, mime_type=mime_type))

    response = ai_client.models.generate_content(
        model="gemini-2.5-flash",
        contents=contents,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return json.loads(response.text)


# ==============================================================================
# 4. ROTAS DA APLICAÇÃO
# ==============================================================================
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    html_path = TEMPLATES_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(500, f"Arquivo index.html não encontrado em {TEMPLATES_DIR}")
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"), status_code=200)


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/health")
def health_check():
    query_all("SELECT 1 AS ok")
    return {"status": "healthy"}


@app.get("/api/config")
def get_config():
    contas = query_all(
        "SELECT id, nome, tipo, fonte_pagamento_padrao, cor_hex FROM contas WHERE ativo = TRUE ORDER BY id"
    )
    categorias = query_all(
        "SELECT id, nome, grupo, teto_mensal FROM categorias WHERE ativo = TRUE ORDER BY nome"
    )
    return {"contas": contas, "categorias": categorias}


@app.post("/api/contas/regra")
def atualizar_regra_conta(payload: RegraContaInput):
    if payload.fonte_pagamento_padrao not in ("pagamento", "vale"):
        raise HTTPException(400, "Fonte inválida. Use 'pagamento' ou 'vale'.")
    execute_sql(
        "UPDATE contas SET fonte_pagamento_padrao = %s WHERE id = %s",
        (str(payload.fonte_pagamento_padrao), int(payload.conta_id)),
    )
    return {"status": "ok"}


@app.post("/api/receitas")
def salvar_receita(payload: ReceitaInput):
    execute_sql(
        """
        INSERT INTO receitas_mensais (ano, mes, valor_pagamento, valor_vale, valor_adicional)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (ano, mes) DO UPDATE SET
            valor_pagamento = EXCLUDED.valor_pagamento,
            valor_vale = EXCLUDED.valor_vale,
            valor_adicional = EXCLUDED.valor_adicional,
            atualizado_em = NOW()
        """,
        (
            int(payload.ano),
            int(payload.mes),
            float(payload.valor_pagamento),
            float(payload.valor_vale),
            float(payload.valor_adicional),
        ),
    )
    return {"status": "ok"}


@app.post("/api/interpretar")
async def interpretar_gasto(
    texto: Optional[str] = Form(None),
    audio: Optional[UploadFile] = File(None),
):
    audio_bytes = await audio.read() if audio else None
    mime = audio.content_type if audio else "audio/webm"

    if not texto and not audio_bytes:
        raise HTTPException(400, "Envie um texto ou grave um áudio.")

    dados = extrair_despesa_com_ia(texto=texto, audio_bytes=audio_bytes, mime_type=mime)

    contas = query_all("SELECT id FROM contas WHERE nome ILIKE %s LIMIT 1", (str(dados.get("conta", "Itau")),))
    cats = query_all("SELECT id FROM categorias WHERE nome ILIKE %s LIMIT 1", (str(dados.get("categoria", "Diversos")),))

    dados["conta_id"] = contas[0]["id"] if contas else 1
    dados["categoria_id"] = cats[0]["id"] if cats else 1
    dados["origem_lancamento"] = "audio_ia" if audio_bytes else "texto_ia"
    return dados


@app.post("/api/importar")
async def importar_planilha(file: UploadFile = File(...)):
    nome_arq = (file.filename or "").lower()
    conteudo = await file.read()
    if not conteudo:
        raise HTTPException(400, "Arquivo vazio.")

    if nome_arq.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(conteudo))
    elif nome_arq.endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(conteudo))
    else:
        raise HTTPException(400, "Envie um arquivo .xlsx, .xls ou .csv.")

    contas_rows = query_all("SELECT id, nome FROM contas")
    cats_rows = query_all("SELECT id, nome FROM categorias")
    contas_map = {r["nome"].lower(): r["id"] for r in contas_rows}
    cats_map = {r["nome"].lower(): r["id"] for r in cats_rows}

    inseridos = 0
    with psycopg.connect(PG_CONNINFO) as conn:
        with conn.cursor() as cur:
            for _, row in df.iterrows():
                venc_raw = str(row.get("Vencimento", row.get("mes_vencimento", "novembro"))).strip().lower()
                if venc_raw.isdigit():
                    mes_num = int(venc_raw)
                else:
                    mes_num = MESES_MAP.get(venc_raw, 11)

                ano_num = int(row.get("Ano", row.get("ano_vencimento", 2026)))
                dt_raw = row.get("Data", row.get("data_compra", date.today().isoformat()))
                dt_compra = pd.to_datetime(dt_raw, dayfirst=True).date()

                conta_raw = str(row.get("Conta", row.get("conta", "Itau"))).strip()
                conta_id = contas_map.get(conta_raw.lower(), contas_map.get("itau", 1))

                cat_raw = str(row.get("Categoria", row.get("categoria", "Diversos"))).strip()
                cat_norm = CAT_NORMALIZE.get(cat_raw, cat_raw)
                cat_id = cats_map.get(cat_norm.lower(), cats_map.get("diversos", 1))

                desc = str(row.get("Descrição", row.get("Descricao", row.get("descricao", "Lançamento")))).strip()
                val_raw = row.get("Valor", row.get("valor", 0))
                valor_num = parse_valor_br(val_raw)
                if valor_num <= 0:
                    continue

                cur.execute(
                    """
                    INSERT INTO despesas (
                        ano_vencimento, mes_vencimento, data_compra, conta_id,
                        categoria_id, descricao, valor, origem_lancamento
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, 'importacao')
                    """,
                    (ano_num, mes_num, dt_compra, int(conta_id), int(cat_id), desc, valor_num),
                )
                inseridos += 1
        conn.commit()

    return {"status": "ok", "importados": inseridos}


@app.post("/api/despesas")
def criar_despesa(item: DespesaInput):
    valor_parcela = round(float(item.valor) / int(item.total_parcelas), 2)
    mes_atual = int(item.mes_vencimento)
    ano_atual = int(item.ano_vencimento)

    with psycopg.connect(PG_CONNINFO) as conn:
        with conn.cursor() as cur:
            for p in range(1, int(item.total_parcelas) + 1):
                desc = f"{item.descricao} ({p}/{item.total_parcelas})" if item.total_parcelas > 1 else item.descricao
                cur.execute(
                    """
                    INSERT INTO despesas (
                        ano_vencimento, mes_vencimento, data_compra, conta_id,
                        categoria_id, descricao, valor, parcela_atual, total_parcelas,
                        fonte_pagamento_override, origem_lancamento
                    ) VALUES (
                        %s, %s, %s, %s,
                        %s, %s, %s, %s, %s,
                        %s, %s
                    )
                    """,
                    (
                        ano_atual,
                        mes_atual,
                        item.data_compra,
                        int(item.conta_id),
                        int(item.categoria_id),
                        str(desc),
                        float(valor_parcela),
                        int(p),
                        int(item.total_parcelas),
                        item.fonte_pagamento_override,
                        str(item.origem_lancamento),
                    ),
                )
                mes_atual += 1
                if mes_atual > 12:
                    mes_atual = 1
                    ano_atual += 1
        conn.commit()

    return {"status": "ok", "parcelas_criadas": int(item.total_parcelas)}


@app.delete("/api/despesas/{despesa_id}")
def excluir_despesa(despesa_id: str):
    execute_sql("DELETE FROM despesas WHERE id::text = %s", (str(despesa_id),))
    return {"status": "ok"}


@app.get("/api/dashboard")
def get_dashboard(ano: int = 2026, mes: int = 12):
    ano = int(ano)
    mes = int(mes)

    receitas = query_all(
        """
        SELECT
            valor_pagamento,
            valor_vale,
            COALESCE(valor_adicional, 0) AS valor_adicional
        FROM receitas_mensais
        WHERE ano = %s AND mes = %s
        """,
        (ano, mes),
    )
    salario_pag = float(receitas[0]["valor_pagamento"]) if receitas else 0.0
    salario_vale = float(receitas[0]["valor_vale"]) if receitas else 0.0
    receita_adicional = float(receitas[0]["valor_adicional"]) if receitas else 0.0

    receitas_por_mes = query_all(
        """
        SELECT
            mes,
            (COALESCE(valor_pagamento, 0) + COALESCE(valor_vale, 0) + COALESCE(valor_adicional, 0)) AS total
        FROM receitas_mensais
        WHERE ano = %s
        ORDER BY mes
        """,
        (ano,),
    )

    por_conta = query_all(
        """
        WITH gastos_conta AS (
            SELECT
                d.conta_id,
                COALESCE(d.fonte_pagamento_override, c.fonte_pagamento_padrao) AS fonte_efetiva,
                SUM(d.valor) AS total
            FROM despesas d
            JOIN contas c ON c.id = d.conta_id
            WHERE d.ano_vencimento = %s AND d.mes_vencimento = %s
            GROUP BY d.conta_id, COALESCE(d.fonte_pagamento_override, c.fonte_pagamento_padrao)
        )
        SELECT
            c.id AS conta_id,
            c.nome AS conta,
            c.tipo,
            c.fonte_pagamento_padrao,
            c.cor_hex,
            COALESCE(gc.fonte_efetiva, c.fonte_pagamento_padrao) AS fonte_efetiva,
            COALESCE(gc.total, 0) AS total
        FROM contas c
        LEFT JOIN gastos_conta gc ON gc.conta_id = c.id
        ORDER BY total DESC
        """,
        (ano, mes),
    )

    por_categoria = query_all(
        """
        SELECT
            cat.nome AS categoria,
            cat.grupo,
            cat.teto_mensal,
            COALESCE(SUM(d.valor), 0) AS total,
            COUNT(d.id) AS qtd_lancamentos
        FROM categorias cat
        LEFT JOIN despesas d
            ON d.categoria_id = cat.id AND d.ano_vencimento = %s AND d.mes_vencimento = %s
        GROUP BY cat.nome, cat.grupo, cat.teto_mensal
        HAVING COALESCE(SUM(d.valor), 0) > 0
        ORDER BY total DESC
        """,
        (ano, mes),
    )

    por_dia = query_all(
        """
        SELECT data_compra::text AS dia, SUM(valor) AS total
        FROM despesas
        WHERE ano_vencimento = %s AND mes_vencimento = %s
        GROUP BY data_compra
        ORDER BY data_compra
        """,
        (ano, mes),
    )

    por_mes = query_all(
        """
        SELECT mes_vencimento AS mes, SUM(valor) AS total
        FROM despesas
        WHERE ano_vencimento = %s
        GROUP BY mes_vencimento
        ORDER BY mes_vencimento
        """,
        (ano,),
    )

    lancamentos = query_all(
        """
        SELECT
            d.id::text AS id,
            d.data_compra::text AS data_compra,
            d.ano_vencimento AS ano_vencimento,
            d.mes_vencimento AS mes_vencimento,
            c.nome AS conta,
            c.tipo AS tipo_conta,
            cat.nome AS categoria,
            d.descricao AS descricao,
            d.valor AS valor,
            COALESCE(d.fonte_pagamento_override, c.fonte_pagamento_padrao) AS fonte_efetiva,
            d.origem_lancamento AS origem_lancamento
        FROM despesas d
        JOIN contas c ON c.id = d.conta_id
        JOIN categorias cat ON cat.id = d.categoria_id
        WHERE d.ano_vencimento = %s AND d.mes_vencimento = %s
        ORDER BY d.data_compra DESC, d.criado_em DESC
        LIMIT 150
        """,
        (ano, mes),
    )

    gasto_pagamento = sum(float(r["total"]) for r in por_conta if r["fonte_efetiva"] == "pagamento")
    gasto_vale = sum(float(r["total"]) for r in por_conta if r["fonte_efetiva"] == "vale")
    renda_total = salario_pag + salario_vale + receita_adicional
    gasto_total = gasto_pagamento + gasto_vale

    return {
        "conciliacao": {
            "salario_pagamento": salario_pag,
            "salario_vale": salario_vale,
            "receita_adicional": receita_adicional,
            "renda_total": renda_total,
            "gasto_pagamento": gasto_pagamento,
            "gasto_vale": gasto_vale,
            "gasto_total": gasto_total,
            "saldo_pagamento": salario_pag - gasto_pagamento,
            "saldo_vale": salario_vale - gasto_vale,
            "saldo_geral": renda_total - gasto_total,
        },
        "por_conta": por_conta,
        "por_categoria": por_categoria,
        "por_dia": por_dia,
        "por_mes": por_mes,
        "receitas_por_mes": receitas_por_mes,
        "lancamentos": lancamentos,
    }