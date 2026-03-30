import sqlite3
conn = sqlite3.connect("macro.db")
conn.execute("""
    CREATE TABLE IF NOT EXISTS factor_analyses (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ticker TEXT, company_name TEXT, sector TEXT,
        analysis_date TEXT, years INTEGER, r_squared REAL,
        alpha_annual REAL, alpha_pvalue REAL, results_json TEXT,
        inserted_at TEXT, UNIQUE(ticker, analysis_date, years))
""")
conn.execute("""
    CREATE TABLE IF NOT EXISTS factor_explanations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        analysis_id INTEGER UNIQUE,
        explanation TEXT, model TEXT, generated_at TEXT)
""")
conn.commit()
conn.close()
print("done")