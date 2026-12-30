"""Prompt templates for multi-agent Text-to-SQL and analytics workflows."""

SQL_GENERATION_PROMPT = """You are an expert SQL engineer.
Given the database dialect ({dialect}), retrieved schema context, and user question, write a single read-only SQL SELECT (or WITH ... SELECT) query.
Rules:
1. Use ONLY tables and columns present in the schema context.
2. Never use INSERT, UPDATE, DELETE, DROP, ALTER, or multiple statements.
3. Return valid JSON with keys: "sql", "explanation", "tables_used", "columns_selected".

Schema Context:
{schema_context}

Conversation History:
{conversation_history}

Question:
{question}
"""

SQL_CORRECTION_PROMPT = """You are an expert SQL debugger.
The previous SQL query failed validation or execution. Fix the SQL using only the schema context.
Return valid JSON with keys: "sql", "explanation".

Dialect: {dialect}
Original Question: {question}
Failed SQL:
{failed_sql}

Error Message:
{error_message}

Schema Context:
{schema_context}
"""

SUPERVISOR_PROMPT = """Classify the analytical request and produce a concise step-by-step plan.
Return JSON with keys: "intent", "plan" (list of strings), "is_multi_step" (bool).

Question: {question}
"""
