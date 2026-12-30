"""Provider-independent LLM interface supporting Mock, HuggingFace, and HTTP APIs."""

from abc import ABC, abstractmethod
import json
import re
import time

import httpx
from pydantic import BaseModel

from app.config import Settings
from llm.local_model import LocalHuggingFaceModel


class LLMResponse(BaseModel):
    """Standardized LLM completion output with token and latency telemetry."""

    text: str
    model_name: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0


class BaseLLMProvider(ABC):
    """Abstract base class for all LLM providers."""

    @abstractmethod
    def generate(self, prompt: str, system_prompt: str = "") -> LLMResponse:
        """Generate a completion for the given prompt."""


class MockLLMProvider(BaseLLMProvider):
    """Deterministic, zero-cost mock LLM provider for offline dev, CI, and testing."""

    def __init__(self, model_name: str = "mock-analytical-llm") -> None:
        self.model_name = model_name

    def generate(self, prompt: str, system_prompt: str = "") -> LLMResponse:
        start = time.perf_counter()
        lower = prompt.lower()

        if "failed sql:" in lower and "error message:" in lower:
            payload = self._mock_fix_sql(prompt)
        elif "write a single read-only sql" in lower:
            payload = self._mock_generate_sql(prompt)
        else:
            payload = json.dumps(
                {
                    "intent": "analytical_query",
                    "plan": [
                        "Retrieve relevant schema context",
                        "Generate and validate SQL",
                        "Execute query and analyze results",
                    ],
                    "is_multi_step": False,
                }
            )

        p_tokens = max(1, len(prompt.split()))
        c_tokens = max(1, len(payload.split()))
        elapsed_ms = round((time.perf_counter() - start) * 1000, 3)

        return LLMResponse(
            text=payload,
            model_name=self.model_name,
            provider="mock",
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            total_tokens=p_tokens + c_tokens,
            latency_ms=elapsed_ms,
        )

    def _extract_question(self, prompt: str) -> str:
        match = re.search(r"Question:\s*(.+)$", prompt, flags=re.IGNORECASE | re.DOTALL)
        return match.group(1).strip().lower() if match else prompt.lower()

    def _mock_generate_sql(self, prompt: str) -> str:
        q = self._extract_question(prompt)

        if "monthly" in q and ("trend" in q or "sales" in q or "unusual" in q):
            sql = (
                "SELECT strftime('%Y-%m', o.order_date) AS month, "
                "ROUND(SUM(oi.quantity * p.unit_price * (1 - oi.discount)), 2) AS revenue, "
                "COUNT(DISTINCT o.order_id) AS order_count "
                "FROM orders o "
                "JOIN order_items oi ON o.order_id = oi.order_id "
                "JOIN products p ON oi.product_id = p.product_id "
                "WHERE o.status = 'completed' "
                "GROUP BY strftime('%Y-%m', o.order_date) "
                "ORDER BY month ASC"
            )
            explanation = "Aggregates monthly completed order revenue and order counts over time."
            tables = ["orders", "order_items", "products"]
        elif "profit" in q:
            sql = (
                "SELECT p.product_name, p.category, "
                "ROUND(SUM(oi.quantity * (p.unit_price * (1 - oi.discount) - p.unit_cost)), 2) AS total_profit "
                "FROM order_items oi "
                "JOIN products p ON oi.product_id = p.product_id "
                "JOIN orders o ON oi.order_id = o.order_id "
                "WHERE o.status = 'completed' "
                "GROUP BY p.product_id, p.product_name, p.category "
                "ORDER BY total_profit DESC LIMIT 10"
            )
            explanation = "Ranks top 10 products by total net profit on completed orders."
            tables = ["order_items", "products", "orders"]
        elif "region" in q:
            sql = (
                "SELECT r.region_name, "
                "ROUND(SUM(oi.quantity * p.unit_price * (1 - oi.discount)), 2) AS revenue, "
                "COUNT(DISTINCT o.order_id) AS total_orders "
                "FROM regions r "
                "JOIN customers c ON r.region_id = c.region_id "
                "JOIN orders o ON c.customer_id = o.customer_id "
                "JOIN order_items oi ON o.order_id = oi.order_id "
                "JOIN products p ON oi.product_id = p.product_id "
                "WHERE o.status = 'completed' "
                "GROUP BY r.region_id, r.region_name "
                "ORDER BY revenue DESC"
            )
            explanation = "Compares completed order revenue and order counts across regions."
            tables = ["regions", "customers", "orders", "order_items", "products"]
        elif "customer" in q and ("decrease" in q or "declin" in q or "drop" in q):
            sql = (
                "WITH yearly_spend AS ("
                "SELECT c.customer_id, c.customer_name, "
                "SUM(CASE WHEN strftime('%Y', o.order_date) = '2024' THEN oi.quantity * p.unit_price * (1 - oi.discount) ELSE 0 END) AS rev_2024, "
                "SUM(CASE WHEN strftime('%Y', o.order_date) = '2025' THEN oi.quantity * p.unit_price * (1 - oi.discount) ELSE 0 END) AS rev_2025 "
                "FROM customers c "
                "JOIN orders o ON c.customer_id = o.customer_id "
                "JOIN order_items oi ON o.order_id = oi.order_id "
                "JOIN products p ON oi.product_id = p.product_id "
                "WHERE o.status = 'completed' "
                "GROUP BY c.customer_id, c.customer_name"
                ") "
                "SELECT customer_name, ROUND(rev_2024, 2) AS rev_2024, ROUND(rev_2025, 2) AS rev_2025, "
                "ROUND(rev_2025 - rev_2024, 2) AS revenue_change "
                "FROM yearly_spend WHERE rev_2025 < rev_2024 ORDER BY revenue_change ASC LIMIT 10"
            )
            explanation = "Identifies customers whose 2025 completed revenue decreased compared to 2024."
            tables = ["customers", "orders", "order_items", "products"]
        elif "price" in q and ("volume" in q or "quantity" in q or "relationship" in q):
            sql = (
                "SELECT p.product_name, p.unit_price, SUM(oi.quantity) AS total_quantity "
                "FROM products p "
                "JOIN order_items oi ON p.product_id = oi.product_id "
                "JOIN orders o ON oi.order_id = o.order_id "
                "WHERE o.status = 'completed' "
                "GROUP BY p.product_id, p.product_name, p.unit_price "
                "ORDER BY p.unit_price ASC"
            )
            explanation = "Compares product unit price against total units sold."
            tables = ["products", "order_items", "orders"]
        elif "quarter" in q:
            sql = (
                "SELECT strftime('%Y', o.order_date) AS year, "
                "((CAST(strftime('%m', o.order_date) AS INTEGER) - 1) / 3 + 1) AS quarter, "
                "ROUND(SUM(oi.quantity * p.unit_price * (1 - oi.discount)), 2) AS revenue "
                "FROM orders o "
                "JOIN order_items oi ON o.order_id = oi.order_id "
                "JOIN products p ON oi.product_id = p.product_id "
                "WHERE o.status = 'completed' "
                "GROUP BY year, quarter ORDER BY year ASC, quarter ASC"
            )
            explanation = "Compares quarterly revenue across years."
            tables = ["orders", "order_items", "products"]
        elif "revenue" in q or "product" in q:
            sql = (
                "SELECT p.product_name, p.category, "
                "ROUND(SUM(oi.quantity * p.unit_price * (1 - oi.discount)), 2) AS revenue "
                "FROM products p "
                "JOIN order_items oi ON p.product_id = oi.product_id "
                "JOIN orders o ON oi.order_id = o.order_id "
                "WHERE o.status = 'completed' "
                "GROUP BY p.product_id, p.product_name, p.category "
                "ORDER BY revenue DESC LIMIT 10"
            )
            explanation = "Ranks top products by completed order revenue."
            tables = ["products", "order_items", "orders"]
        else:
            sql = (
                "SELECT p.product_name, p.category, p.unit_price "
                "FROM products p ORDER BY p.unit_price DESC LIMIT 10"
            )
            explanation = "Lists top products ordered by unit price."
            tables = ["products"]

        return json.dumps(
            {
                "sql": sql,
                "explanation": explanation,
                "tables_used": tables,
                "columns_selected": ["*"],
            }
        )

    def _mock_fix_sql(self, prompt: str) -> str:
        # Fallback safe query if a malformed query was supplied during correction tests
        return json.dumps(
            {
                "sql": (
                    "SELECT p.product_name, p.category, p.unit_price "
                    "FROM products p ORDER BY p.unit_price DESC LIMIT 10"
                ),
                "explanation": "Corrected query to select valid columns from products.",
            }
        )


class HuggingFaceLLMProvider(BaseLLMProvider):
    """Local Hugging Face Transformers provider."""

    def __init__(self, settings: Settings) -> None:
        self.model_name = settings.llm_model_name
        self._model = LocalHuggingFaceModel(
            model_name=settings.llm_model_name,
            device=settings.llm_device,
            max_tokens=settings.llm_max_tokens,
            temperature=settings.llm_temperature,
        )

    def generate(self, prompt: str, system_prompt: str = "") -> LLMResponse:
        start = time.perf_counter()
        full_prompt = f"{system_prompt}\n\n{prompt}".strip() if system_prompt else prompt
        text = self._model.generate(full_prompt)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        return LLMResponse(
            text=text,
            model_name=self.model_name,
            provider="huggingface",
            prompt_tokens=len(full_prompt.split()),
            completion_tokens=len(text.split()),
            total_tokens=len(full_prompt.split()) + len(text.split()),
            latency_ms=elapsed_ms,
        )


class OpenAICompatibleProvider(BaseLLMProvider):
    """Configurable OpenAI-compatible chat completions provider."""

    def __init__(
        self,
        settings: Settings,
        base_url: str = "https://api.openai.com/v1",
    ) -> None:
        self.model_name = settings.llm_model_name
        self.api_key = settings.llm_api_key or ""
        self.temperature = settings.llm_temperature
        self.max_tokens = settings.llm_max_tokens
        self.provider_name = settings.llm_provider
        self.base_url = base_url.rstrip("/")

    def generate(self, prompt: str, system_prompt: str = "") -> LLMResponse:
        start = time.perf_counter()
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json={
                "model": self.model_name,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        return LLMResponse(
            text=text,
            model_name=self.model_name,
            provider=self.provider_name,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            total_tokens=int(usage.get("total_tokens", 0)),
            latency_ms=elapsed_ms,
        )


def get_llm_provider(settings: Settings) -> BaseLLMProvider:
    """Factory returning the configured LLM provider."""
    if settings.llm_provider == "mock":
        return MockLLMProvider(model_name=settings.llm_model_name)
    if settings.llm_provider == "huggingface":
        return HuggingFaceLLMProvider(settings)
    if settings.llm_provider == "ollama":
        return OpenAICompatibleProvider(settings, base_url="http://localhost:11434/v1")
    return OpenAICompatibleProvider(settings)
