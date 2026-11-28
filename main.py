import os
import json
import logging
from decimal import Decimal
from datetime import date
from typing import Optional
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from sqlalchemy import create_engine, text
from sqlalchemy.pool import NullPool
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

DATABASE_URL = RAW_DATABASE_URL.strip()
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql+psycopg://", 1)
elif DATABASE_URL.startswith("postgresql://"):
    DATABASE_URL = DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1)

if "sslmode=" not in DATABASE_URL:
    separator = "&" if "?" in DATABASE_URL else "?"
    DATABASE_URL = f"{DATABASE_URL}{separator}sslmode=require"

engine = create_engine(
    DATABASE_URL,
    poolclass=NullPool,
    connect_args={"sslmode": "require"},
)

ai_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

app = FastAPI(title="Gestão Financeira Pessoal")
templates = Jinja2Templates(directory="templates")


def fetch_dicts(conn, sql: str, params: Optional[dict] = None) -> list[dict]:
    """Executa SQL e converte linhas para dicionários seguros sem usar .mappings()."""
    res = conn.execute(text(sql), params or {})
    keys = list(res.keys())
    rows = res.fetchall()
    output = []
    for row in rows:
        item = {}
        for k, v in zip(keys, row):
            if isinstance(v, Decimal):
                item[k] = float(v)
            else:
                item[k] = v
        output.append(item)
    return output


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
        observacao TEXT,
        atualizado_em TIMESTAMPTZ DEFAULT NOW(),
        UNIQUE (ano, mes)
    );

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
    with engine.begin() as conn:
        for stmt in [s.strip() for s in ddl.split(";") if s.strip()]:
            conn.execute(text(stmt))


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
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health")
def health_check():
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    return {"status": "healthy"}


@app.get("/api/config")
def get_config():
    with engine.connect() as conn:
        contas = fetch_dicts(
            conn,
            "SELECT id, nome, tipo, fonte_pagamento_padrao, cor_hex FROM contas WHERE ativo = TRUE ORDER BY id",
        )
        categorias = fetch_dicts(
            conn,
            "SELECT id, nome, grupo, teto_mensal FROM categorias WHERE ativo = TRUE ORDER BY nome",
        )
    return {"contas": contas, "categorias": categorias}


@app.post("/api/contas/regra")
def atualizar_regra_conta(payload: RegraContaInput):
    if payload.fonte_pagamento_padrao not in ("pagamento", "vale"):
        raise HTTPException(400, "Fonte inválida. Use 'pagamento' ou 'vale'.")
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE contas SET fonte_pagamento_padrao = :fonte WHERE id = :id"),
            {"fonte": payload.fonte_pagamento_padrao, "id": payload.conta_id},
        )
    return {"status": "ok"}


@app.post("/api/receitas")
def salvar_receita(payload: ReceitaInput):
    with engine.begin() as conn:
        conn.execute(
            text("""
                INSERT INTO receitas_mensais (ano, mes, valor_pagamento, valor_vale)
                VALUES (:ano, :mes, :pag, :vale)
                ON CONFLICT (ano, mes) DO UPDATE SET
                    valor_pagamento = EXCLUDED.valor_pagamento,
                    valor_vale = EXCLUDED.valor_vale,
                    atualizado_em = NOW()
            """),
            {
                "ano": payload.ano,
                "mes": payload.mes,
                "pag": payload.valor_pagamento,
                "vale": payload.valor_vale,
            },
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

    with engine.connect() as conn:
        conta = conn.execute(
            text("SELECT id FROM contas WHERE nome ILIKE :n LIMIT 1"), {"n": dados.get("conta", "Itau")}
        ).scalar()
        cat = conn.execute(
            text("SELECT id FROM categorias WHERE nome ILIKE :n LIMIT 1"), {"n": dados.get("categoria", "Diversos")}
        ).scalar()

    dados["conta_id"] = conta or 1
    dados["categoria_id"] = cat or 1
    dados["origem_lancamento"] = "audio_ia" if audio_bytes else "texto_ia"
    return dados


@app.post("/api/despesas")
def criar_despesa(item: DespesaInput):
    valor_parcela = round(item.valor / item.total_parcelas, 2)
    mes_atual = item.mes_vencimento
    ano_atual = item.ano_vencimento

    with engine.begin() as conn:
        for p in range(1, item.total_parcelas + 1):
            desc = f"{item.descricao} ({p}/{item.total_parcelas})" if item.total_parcelas > 1 else item.descricao
            conn.execute(
                text("""
                    INSERT INTO despesas (
                        ano_vencimento, mes_vencimento, data_compra, conta_id,
                        categoria_id, descricao, valor, parcela_atual, total_parcelas,
                        fonte_pagamento_override, origem_lancamento
                    ) VALUES (
                        :ano, :mes, :data_compra, :conta_id,
                        :categoria_id, :descricao, :valor, :p_atual, :p_total,
                        :override, :origem
                    )
                """),
                {
                    "ano": ano_atual,
                    "mes": mes_atual,
                    "data_compra": item.data_compra,
                    "conta_id": item.conta_id,
                    "categoria_id": item.categoria_id,
                    "descricao": desc,
                    "valor": valor_parcela,
                    "p_atual": p,
                    "p_total": item.total_parcelas,
                    "override": item.fonte_pagamento_override,
                    "origem": item.origem_lancamento,
                },
            )
            mes_atual += 1
            if mes_atual > 12:
                mes_atual = 1
                ano_atual += 1

    return {"status": "ok", "parcelas_criadas": item.total_parcelas}


@app.delete("/api/despesas/{despesa_id}")
def excluir_despesa(despesa_id: str):
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM despesas WHERE id::text = :id"), {"id": despesa_id})
    return {"status": "ok"}


@app.get("/api/dashboard")
def get_dashboard(ano: int = 2026, mes: int = 11):
    with engine.connect() as conn:
        receitas = fetch_dicts(
            conn,
            "SELECT valor_pagamento, valor_vale FROM receitas_mensais WHERE ano = :ano AND mes = :mes",
            {"ano": ano, "mes": mes},
        )
        salario_pag = float(receitas[0]["valor_pagamento"]) if receitas else 0.0
        salario_vale = float(receitas[0]["valor_vale"]) if receitas else 0.0

        por_conta = fetch_dicts(
            conn,
            """
            WITH gastos_conta AS (
                SELECT
                    d.conta_id,
                    COALESCE(d.fonte_pagamento_override, c.fonte_pagamento_padrao) AS fonte_efetiva,
                    SUM(d.valor) AS total
                FROM despesas d
                JOIN contas c ON c.id = d.conta_id
                WHERE d.ano_vencimento = :ano AND d.mes_vencimento = :mes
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
            {"ano": ano, "mes": mes},
        )

        por_categoria = fetch_dicts(
            conn,
            """
            SELECT
                cat.nome AS categoria,
                cat.grupo,
                cat.teto_mensal,
                COALESCE(SUM(d.valor), 0) AS total,
                COUNT(d.id) AS qtd_lancamentos
            FROM categorias cat
            LEFT JOIN despesas d
                ON d.categoria_id = cat.id AND d.ano_vencimento = :ano AND d.mes_vencimento = :mes
            GROUP BY cat.nome, cat.grupo, cat.teto_mensal
            HAVING COALESCE(SUM(d.valor), 0) > 0
            ORDER BY total DESC
            """,
            {"ano": ano, "mes": mes},
        )

        por_dia = fetch_dicts(
            conn,
            """
            SELECT data_compra::text AS dia, SUM(valor) AS total
            FROM despesas
            WHERE ano_vencimento = :ano AND mes_vencimento = :mes
            GROUP BY data_compra
            ORDER BY data_compra
            """,
            {"ano": ano, "mes": mes},
        )

        por_mes = fetch_dicts(
            conn,
            """
            SELECT mes_vencimento AS mes, SUM(valor) AS total
            FROM despesas
            WHERE ano_vencimento = :ano
            GROUP BY mes_vencimento
            ORDER BY mes_vencimento
            """,
            {"ano": ano},
        )

        lancamentos = fetch_dicts(
            conn,
            """
            SELECT
                d.id::text AS id,
                d.data_compra::text AS data_compra,
                c.nome AS conta,
                cat.nome AS categoria,
                d.descricao AS descricao,
                d.valor AS valor,
                COALESCE(d.fonte_pagamento_override, c.fonte_pagamento_padrao) AS fonte_efetiva,
                d.origem_lancamento AS origem_lancamento
            FROM despesas d
            JOIN contas c ON c.id = d.conta_id
            JOIN categorias cat ON cat.id = d.categoria_id
            WHERE d.ano_vencimento = :ano AND d.mes_vencimento = :mes
            ORDER BY d.data_compra DESC, d.criado_em DESC
            LIMIT 150
            """,
            {"ano": ano, "mes": mes},
        )

    gasto_pagamento = sum(float(r["total"]) for r in por_conta if r["fonte_efetiva"] == "pagamento")
    gasto_vale = sum(float(r["total"]) for r in por_conta if r["fonte_efetiva"] == "vale")

    return {
        "conciliacao": {
            "salario_pagamento": salario_pag,
            "salario_vale": salario_vale,
            "renda_total": salario_pag + salario_vale,
            "gasto_pagamento": gasto_pagamento,
            "gasto_vale": gasto_vale,
            "gasto_total": gasto_pagamento + gasto_vale,
            "saldo_pagamento": salario_pag - gasto_pagamento,
            "saldo_vale": salario_vale - gasto_vale,
            "saldo_geral": (salario_pag + salario_vale) - (gasto_pagamento + gasto_vale),
        },
        "por_conta": por_conta,
        "por_categoria": por_categoria,
        "por_dia": por_dia,
        "por_mes": por_mes,
        "lancamentos": lancamentos,
    }