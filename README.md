# Agentic Data Intelligence – Autonomous Analytics Platform

An end-to-end, production-oriented AI/ML engineering platform that enables users to query and analyze relational databases using natural language through **Hybrid RAG**, **SQLGlot AST Validation**, **LangGraph Multi-Agent Orchestration**, **Deterministic Statistical Analysis**, **Plotly Visualizations**, and **Answer Verification**.

> **Status**: Phase 1 (Architecture, Environment, Configuration, Logging, Sample Database, and FastAPI Health Check) is complete.

---

## Quick Start (Windows / Python 3.11)

### 1. Create and Activate Virtual Environment

```powershell
# Using Python 3.11
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Phase 1 Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure Environment Variables

```powershell
Copy-Item .env.example .env
```

Edit `.env` as needed (defaults use `sqlite` with `datasets/sample_sales.db` and `LLM_PROVIDER=mock` so everything runs locally without paid API keys).

### 4. Initialize the Sample Database

```powershell
python scripts/init_sample_db.py
```

### 5. Run Tests

```powershell
pytest
```

### 6. Start the FastAPI Server

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Then visit `http://127.0.0.1:8000/api/v1/health` or `http://127.0.0.1:8000/docs`.

---

## License

MIT License — see [LICENSE](LICENSE).
