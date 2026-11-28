import os
import json
from datetime import date
from typing import Optional
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from sqlalchemy import create_engine, text
from sqlalchemy.pool import NullPool
from google import genai
from google.genai import types

# ==============================================================================
# 1. CONFIGURAÇÃO DO BANCO DE DADOS (SUPABASE TRANSACTION POOLER + PSYCOPG3 + SSL)
# ==============================================================================
RAW_DATABASE_URL = os.getenv("DATABASE_URL")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not RAW_DATABASE_URL:
    raise RuntimeError("A variável de ambiente DATABASE_URL não está configurada.")

# Garante o driver psycopg (v3) exigido pelo SQLAlchemy 2.1+
DATABASE_URL = RAW_DATABASE_URL.strip()
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql+psycopg://", 1)
elif DATABASE_URL.startswith("postgresql://"):
    DATABASE_URL = DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1)

# Adiciona sslmode=require automaticamente caso não esteja presente na URL
if "sslmode=" not in DATABASE_URL:
    separator = "&" if "?" in DATABASE_URL else "?"
    DATABASE_URL = f"{DATABASE_URL}{separator}sslmode=require"

# NullPool evita conflito de conexões ociosas com o PgBouncer/Transaction Pooler (porta 6543)
engine = create_engine(
    DATABASE_URL,
    poolclass=NullPool,
    connect_args={"sslmode": "require"},
)

ai_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

app = FastAPI(title="Gestão Financeira Pessoal")
templates = Jinja2Templates(directory="templates")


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
    fonte_pagamento_padrao: str  # 'pagamento' ou 'vale'


# ==============================================================================
# 3. INTERPRETAÇÃO INTELIGENTE POR TEXTO OU ÁUDIO (GEMINI)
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
    """Rota rápida para o Render verificar se a aplicação e o banco estão online."""
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    return {"status": "healthy"}


@app.get("/api/config")
def get_config():
    with engine.connect() as conn:
        contas = conn.execute(
            text("SELECT id, nome, tipo, fonte_pagamento_padrao, cor_hex FROM contas WHERE ativo = TRUE ORDER BY id")
        ).mappings().all()
        categorias = conn.execute(
            text("SELECT id, nome, grupo, teto_mensal FROM categorias WHERE ativo = TRUE ORDER BY nome")
        ).mappings().all()
    return {"contas": list(contas), "categorias": list(categorias)}


@app.post("/api/contas/regra")
def atualizar_regra_conta(payload: RegraContaInput):
    """Alterna no Dashboard se o Cartão X será pago com 'pagamento' (Salário) ou 'vale'."""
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
        # 1. Receitas (Salário/Pagamento e Vale)
        rec = conn.execute(
            text("SELECT valor_pagamento, valor_vale FROM receitas_mensais WHERE ano = :ano AND mes = :mes"),
            {"ano": ano, "mes": mes},
        ).mappings().first()
        salario_pag = float(rec["valor_pagamento"]) if rec else 0.0
        salario_vale = float(rec["valor_vale"]) if rec else 0.0

        # 2. Gastos por Conta/Cartão e Fonte Pagadora
        por_conta = conn.execute(
            text("""
                SELECT
                    c.id AS conta_id,
                    c.nome AS conta,
                    c.tipo,
                    c.fonte_pagamento_padrao,
                    c.cor_hex,
                    COALESCE(d.fonte_pagamento_override, c.fonte_pagamento_padrao) AS fonte_efetiva,
                    COALESCE(SUM(d.valor), 0) AS total
                FROM contas c
                LEFT JOIN despesas d
                    ON d.conta_id = c.id AND d.ano_vencimento = :ano AND d.mes_vencimento = :mes
                GROUP BY c.id, c.nome, c.tipo, c.fonte_pagamento_padrao, c.cor_hex, fonte_efetiva
                ORDER BY total DESC
            """),
            {"ano": ano, "mes": mes},
        ).mappings().all()

        # 3. Gastos por Categoria vs Teto Mensal
        por_categoria = conn.execute(
            text("""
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
            """),
            {"ano": ano, "mes": mes},
        ).mappings().all()

        # 4. Evolução Diária (Data da Compra)
        por_dia = conn.execute(
            text("""
                SELECT data_compra::text AS dia, SUM(valor) AS total
                FROM despesas
                WHERE ano_vencimento = :ano AND mes_vencimento = :mes
                GROUP BY data_compra
                ORDER BY data_compra
            """),
            {"ano": ano, "mes": mes},
        ).mappings().all()

        # 5. Evolução Mensal no Ano
        por_mes = conn.execute(
            text("""
                SELECT mes_vencimento AS mes, SUM(valor) AS total
                FROM despesas
                WHERE ano_vencimento = :ano
                GROUP BY mes_vencimento
                ORDER BY mes_vencimento
            """),
            {"ano": ano},
        ).mappings().all()

        # 6. Extrato do Mês
        lancamentos = conn.execute(
            text("""
                SELECT
                    d.id::text, d.data_compra::text, c.nome AS conta,
                    cat.nome AS categoria, d.descricao, d.valor,
                    COALESCE(d.fonte_pagamento_override, c.fonte_pagamento_padrao) AS fonte_efetiva,
                    d.origem_lancamento
                FROM despesas d
                JOIN contas c ON c.id = d.conta_id
                JOIN categorias cat ON cat.id = d.categoria_id
                WHERE d.ano_vencimento = :ano AND d.mes_vencimento = :mes
                ORDER BY d.data_compra DESC, d.criado_em DESC
                LIMIT 150
            """),
            {"ano": ano, "mes": mes},
        ).mappings().all()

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
        "por_conta": [dict(r) for r in por_conta],
        "por_categoria": [dict(r) for r in por_categoria],
        "por_dia": [dict(r) for r in por_dia],
        "por_mes": [dict(r) for r in por_mes],
        "lancamentos": [dict(r) for r in lancamentos],
    }