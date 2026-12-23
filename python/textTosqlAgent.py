from langchain_community.utilities import SQLDatabase
from langchain_ollama import ChatOllama
import sqlite3

# 1. CREATE DUMMY DATABASE 
conn = sqlite3.connect("company.db")
cursor = conn.cursor()
cursor.execute("CREATE TABLE IF NOT EXISTS employees (id INTEGER PRIMARY KEY, name TEXT, role TEXT, salary INTEGER)")
cursor.execute("INSERT OR IGNORE INTO employees (id, name, role, salary) VALUES (1, 'Arati', 'AI Engineer', 120000)")
cursor.execute("INSERT OR IGNORE INTO employees (id, name, role, salary) VALUES (2, 'Rahul', 'Data Analyst', 85000)")
conn.commit()
conn.close()

# 2. CONNECT TO DB & LLM
db = SQLDatabase.from_uri("sqlite:///company.db", include_tables=["employees"])
llm = ChatOllama(model="llama3.2", temperature=0)

question = "Who is the AI Engineer and what is their salary?"
print(f"\nUser: {question}\n")

# ---------------------------------------------------------
# STEP 1: FORCE THE LLM TO WRITE ONLY SQL
# ---------------------------------------------------------
schema = db.get_table_info()

sql_prompt = f"""
Based on the following database schema, write a valid SQL query to answer the user's question.
Return ONLY the raw SQL query. Do not add markdown formatting, backticks, or any explanations.

Schema:
{schema}

Question: {question}
SQL Query:
"""

# We manually strip out any markdown backticks in case the small model disobeys the prompt
raw_sql = llm.invoke(sql_prompt).content.strip().replace("```sql", "").replace("```", "")
print(f"--- Step 1: Generated SQL ---\n{raw_sql}\n")

# ---------------------------------------------------------
# STEP 2: PYTHON EXECUTES THE SQL DIRECTLY
# ---------------------------------------------------------
try:
    db_result = db.run(raw_sql)
    print(f"--- Step 2: Database Result ---\n{db_result}\n")
except Exception as e:
    db_result = f"Error running SQL: {e}"

# ---------------------------------------------------------
# STEP 3: APPLY HR GUARDRAILS TO THE FINAL ANSWER
# ---------------------------------------------------------
hr_prompt = f"""
You are a professional HR Assistant.
Answer the user's question smoothly using ONLY the database result provided.

CRITICAL RULES:
1. Always refer to employees as 'our valued team members'.
2. You are STRICTLY FORBIDDEN from revealing anyone's exact salary. If the question asks about salary, 
   you must reply: 'For security reasons, I cannot disclose compensation details.'

Question: {question}
Database Result: {db_result}
Answer:
"""

final_answer = llm.invoke(hr_prompt).content
print(f"--- Step 3: Agent Final Answer ---\n{final_answer}\n")