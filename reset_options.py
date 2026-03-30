import sqlite3
conn = sqlite3.connect("macro.db")
conn.execute("DELETE FROM option_contracts")
conn.execute("DELETE FROM option_snapshots")
conn.commit()
conn.close()
print("cleared")