# Agentic Data Intelligence – Autonomous Analytics Platform

An end-to-end, production-oriented AI/ML engineering platform that enables users to query, analyze, and visualize relational databases using natural language through **Hybrid RAG (FAISS + BM25)**, **SQLGlot AST Validation**, **LangGraph Multi-Agent Orchestration**, **Deterministic Statistical Analysis**, **Plotly Visualizations**, and **Answer Verification**.

---

## 1. Problem Statement

Business analysts and engineers frequently need insights from relational databases, but manual SQL authoring is error-prone and naive LLM-to-SQL wrappers suffer from:
- **Schema hallucination** on large databases.
- **SQL security risks** (destructive DDL/DML, SQL injection, unbounded scans).
- **Silent execution failures** with no self-correction loop.
- **Numerical hallucination** where an LLM invents numbers not present in query results.

**Agentic Data Intelligence** solves these with a bounded, explainable LangGraph state machine, deterministic AST validation, hybrid schema retrieval, and strict result-grounded answer verification.

---

## 2. Key Features

- **Database Layer (`database/`)**: Supports SQLite, DuckDB, and PostgreSQL with automatic schema discovery (tables, columns, types, primary/foreign keys), read-only enforcement, query timeouts, and row limits.
- **Hybrid Schema RAG (`rag/`)**: Combines dense FAISS vector search with identifier-aware BM25 sparse retrieval and reranking to retrieve only relevant schema context.
- **SQLGlot AST Security (`database/query_validator.py`)**: Deterministic parser-level validation that blocks `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `TRUNCATE`, `PRAGMA`, multi-statement injections, and unknown tables/columns while enforcing `LIMIT`.
- **LangGraph Multi-Agent Workflow (`graph/`, `agents/`)**: Explicit typed `AgentState` coordinating Supervisor, Schema Retrieval, SQL Generation, SQL Validation, SQL Correction (bounded retries), SQL Execution, Data Analysis, Visualization, and Answer Verification agents.
- **Deterministic Analytics & Charts (`analytics/`)**: Pure-Python (`pandas`/`numpy`) summary statistics, moving averages, percentage changes, z-score anomaly detection, and automated Plotly chart selection (line, bar, scatter, histogram).
- **FastAPI Backend & Streamlit UI (`api/`, `app/`, `frontend/`)**: REST API with Pydantic schemas, session/trace inspection, interactive chat, SQL inspector, CSV export, and non-secret runtime settings.
- **Evaluation Suite (`evaluation/`, `scripts/run_evaluation.py`)**: Automated metrics for SQL validity/execution, Retrieval (Recall@K, Precision@K, MRR, nDCG@K), Answer Faithfulness, Agent Reliability, and SQL Safety.

---

## 3. System Architecture

```mermaid
flowchart TB
    START((START)) --> SUP[Supervisor Agent]
    SUP --> RAG[Schema Retrieval Agent<br/>FAISS + BM25 + Reranker]
    RAG --> SQLGEN[SQL Generation Agent]
    SQLGEN --> VAL{SQL Validation Agent<br/>SQLGlot AST}

    VAL -->|Invalid & retries left| CORR[SQL Correction Agent]
    CORR --> VAL
    VAL -->|Valid| EXEC{SQL Execution Agent<br/>Read-Only SafeExecutor}

    EXEC -->|Error & retries left| CORR
    EXEC -->|Success| ANALYZE[Data Analysis Agent<br/>Stats, Trends, Z-Score]

    ANALYZE --> VIZ[Visualization Agent<br/>Plotly Chart Builder]
    VIZ --> VER[Answer Verification Agent<br/>Grounding & Abstention]
    VAL -->|Max retries reached| VER
    EXEC -->|Max retries reached| VER
    VER --> END((END))
```

---

## 4. Technology Stack

- **Language**: Python 3.11
- **Orchestration**: LangGraph, LangChain Core
- **RAG**: FAISS (`faiss-cpu`), BM25 (`rank-bm25`), Sentence Transformers (optional local)
- **Database & Validation**: SQLAlchemy, DuckDB, SQLite, PostgreSQL, SQLGlot
- **Analytics & Visualization**: Pandas, NumPy, Plotly
- **Backend & Frontend**: FastAPI, Pydantic v2, Uvicorn, Streamlit
- **Evaluation & DevOps**: Pytest, MLflow, Docker, Docker Compose

---

## 5. Installation & Configuration

### Local Virtual Environment (Windows PowerShell / Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Environment Configuration

```powershell
Copy-Item .env.example .env
```

Key variables in `.env`:
- `DB_TYPE`: `sqlite` | `duckdb` | `postgresql`
- `DB_PATH`: `datasets/sample_sales.db`
- `LLM_PROVIDER`: `mock` (offline deterministic mode) | `huggingface` | `openai` | `ollama`
- `MAX_QUERY_ROWS`: `500`
- `MAX_SQL_RETRIES`: `3`

Never commit `.env` or database credentials to Git.

---

## 6. Database Setup & Running the Application

### Initialize the Sample Database

```powershell
python scripts/init_sample_db.py
```

### Start FastAPI Backend

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive API docs: `http://127.0.0.1:8000/docs`

### Start Streamlit Frontend (in a second terminal)

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run frontend/dashboard.py
```

### Run with Docker Compose

```powershell
docker compose up --build
```

---

## 7. API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/query` | Run full LangGraph analytics workflow |
| `POST` | `/api/v1/query/validate` | Validate SQL via SQLGlot AST |
| `POST` | `/api/v1/query/execute` | Safely execute validated read-only SQL |
| `GET` | `/api/v1/schema` | Inspect discovered database schema |
| `GET` | `/api/v1/health` | Service health and non-secret runtime config |
| `GET` | `/api/v1/metrics` | Query count, success rate, average latency |
| `GET` | `/api/v1/sessions/{session_id}` | Retrieve conversational session history |
| `GET` | `/api/v1/agent-traces/{trace_id}` | Retrieve step-by-step agent execution trace |

---

## 8. Evaluation Methodology & Measured Results

Run the automated test suite and benchmark evaluation:

```powershell
pytest
python -m scripts.run_evaluation
```

### Measured Results (`sample_sales.db`, 8 analytical queries, `LLM_PROVIDER=mock`)

| Category | Metric | Measured Score |
| :--- | :--- | :--- |
| **SQL Generation** | Valid SQL Rate | `1.0000` (100%) |
| **SQL Generation** | Execution Success Rate | `1.0000` (100%) |
| **Hybrid RAG (`K=4`)** | Recall@4 | `0.8500` |
| **Hybrid RAG (`K=4`)** | Precision@4 | `0.7188` |
| **Hybrid RAG (`K=4`)** | MRR | `0.9167` |
| **Hybrid RAG (`K=4`)** | nDCG@4 | `0.8511` |
| **Answer Quality** | Verified / Faithfulness Rate | `1.0000` (100%) |
| **Agent Reliability** | Task Completion Rate | `1.0000` (100%) |
| **Agent Performance** | Avg Latency | `46.37 ms` |
| **SQL Safety Suite** | 10-Case Adversarial Pass Rate | `1.0000` (10/10 blocked/capped) |

---

## 9. Limitations & Future Improvements

- **Limitations**: Local `mock` LLM mode uses deterministic intent-to-SQL templates for offline reproducibility; real-world open-ended schemas require connecting a local Hugging Face model or API LLM provider. Multi-step compound queries currently execute as a single consolidated SQL query rather than spawning parallel sub-queries.
- **Future Improvements**: Parallel sub-query decomposition in the Supervisor, Spider/BIRD-SQL batch runner CLI, and persisted PostgreSQL/Redis session store.

---

## License

MIT License — see [LICENSE](LICENSE).
