import os
import pandas as pd
from sqlalchemy import create_engine, text

DATABASE_URL = os.getenv("DATABASE_URL")
engine = create_engine(DATABASE_URL)

MESES_MAP = {
    "janeiro": 1, "fevereiro": 2, "março": 3, "abril": 4,
    "maio": 5, "junho": 6, "julho": 7, "agosto": 8,
    "setembro": 9, "outubro": 10, "novembro": 11, "dezembro": 12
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

def parse_valor(v):
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).replace("R$", "").replace("\xa0", "").replace(" ", "").replace(".", "").replace(",", ".")
    return float(s)

df = pd.read_excel("dg.xlsx", sheet_name="Planilha1")

with engine.begin() as conn:
    contas_db = dict(conn.execute(text("SELECT nome, id FROM contas")).fetchall())
    cats_db = dict(conn.execute(text("SELECT nome, id FROM categorias")).fetchall())

    for _, row in df.iterrows():
        mes_num = MESES_MAP[str(row["Vencimento"]).strip().lower()]
        cat_raw = str(row["Categoria"]).strip()
        cat_nome = CAT_NORMALIZE.get(cat_raw, cat_raw)
        cat_id = cats_db.get(cat_nome, cats_db["Diversos"])
        conta_id = contas_db.get(str(row["Conta"]).strip(), contas_db["Itau"])

        conn.execute(
            text("""
                INSERT INTO despesas (
                    ano_vencimento, mes_vencimento, data_compra,
                    conta_id, categoria_id, descricao, valor, origem_lancamento
                ) VALUES (:ano, :mes, :dt, :conta, :cat, :desc, :val, 'importacao')
            """),
            {
                "ano": int(row["Ano"]),
                "mes": mes_num,
                "dt": pd.to_datetime(row["Data"]).date(),
                "conta": conta_id,
                "cat": cat_id,
                "desc": str(row["Descrição"]).strip(),
                "val": parse_valor(row["Valor"]),
            },
        )

print(f"Importação concluída: {len(df)} registros inseridos.")