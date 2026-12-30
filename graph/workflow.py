"""Explicit LangGraph StateGraph wiring the multi-agent analytics pipeline."""

import uuid
from typing import Any

from langgraph.graph import END, START, StateGraph

from agents.analysis_agent import DataAnalysisAgent
from agents.correction_agent import SQLCorrectionAgent
from agents.execution_agent import SQLExecutionAgent
from agents.schema_agent import SchemaRetrievalAgent
from agents.sql_agent import SQLGenerationAgent
from agents.supervisor import SupervisorAgent
from agents.validation_agent import SQLValidationAgent
from agents.verification_agent import AnswerVerificationAgent
from agents.visualization_agent import VisualizationAgent
from database.query_validator import QueryValidator
from database.safe_executor import SafeExecutor
from graph.routing import route_after_execution, route_after_validation
from graph.state import AgentState
from llm.provider import BaseLLMProvider
from rag.hybrid_search import HybridRetriever


class AnalyticsWorkflow:
    """Compiled LangGraph multi-agent workflow for autonomous data analytics."""

    def __init__(
        self,
        llm: BaseLLMProvider,
        retriever: HybridRetriever,
        validator: QueryValidator,
        executor: SafeExecutor,
        dialect: str = "sqlite",
        max_sql_retries: int = 3,
    ) -> None:
        self.max_sql_retries = max_sql_retries
        self.supervisor = SupervisorAgent(llm=llm)
        self.schema_agent = SchemaRetrievalAgent(retriever=retriever)
        self.sql_agent = SQLGenerationAgent(llm=llm, dialect=dialect)
        self.validation_agent = SQLValidationAgent(validator=validator)
        self.correction_agent = SQLCorrectionAgent(llm=llm, dialect=dialect)
        self.execution_agent = SQLExecutionAgent(executor=executor)
        self.analysis_agent = DataAnalysisAgent()
        self.visualization_agent = VisualizationAgent()
        self.verification_agent = AnswerVerificationAgent()
        self.graph = self._build_graph()

    def _build_graph(self) -> Any:
        builder = StateGraph(AgentState)

        builder.add_node("supervisor", self.supervisor.run)
        builder.add_node("schema_retrieval", self.schema_agent.run)
        builder.add_node("sql_generation", self.sql_agent.run)
        builder.add_node("sql_validation", self.validation_agent.run)
        builder.add_node("sql_correction", self.correction_agent.run)
        builder.add_node("sql_execution", self.execution_agent.run)
        builder.add_node("data_analysis", self.analysis_agent.run)
        builder.add_node("visualization", self.visualization_agent.run)
        builder.add_node("answer_verification", self.verification_agent.run)

        builder.add_edge(START, "supervisor")
        builder.add_edge("supervisor", "schema_retrieval")
        builder.add_edge("schema_retrieval", "sql_generation")
        builder.add_edge("sql_generation", "sql_validation")

        builder.add_conditional_edges(
            "sql_validation",
            route_after_validation,
            {
                "sql_execution": "sql_execution",
                "sql_correction": "sql_correction",
                "answer_verification": "answer_verification",
            },
        )
        builder.add_edge("sql_correction", "sql_validation")

        builder.add_conditional_edges(
            "sql_execution",
            route_after_execution,
            {
                "data_analysis": "data_analysis",
                "sql_correction": "sql_correction",
                "answer_verification": "answer_verification",
            },
        )

        builder.add_edge("data_analysis", "visualization")
        builder.add_edge("visualization", "answer_verification")
        builder.add_edge("answer_verification", END)

        return builder.compile()

    def run(
        self,
        question: str,
        session_id: str | None = None,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> AgentState:
        """Execute the full multi-agent analytics workflow for a natural-language question."""
        initial_state: AgentState = {
            "session_id": session_id or str(uuid.uuid4()),
            "trace_id": str(uuid.uuid4()),
            "question": question,
            "conversation_history": conversation_history or [],
            "retry_count": 0,
            "max_sql_retries": self.max_sql_retries,
            "verification_retries": 0,
            "token_usage": {"prompt": 0, "completion": 0, "total": 0},
            "agent_trace": [],
        }
        return self.graph.invoke(initial_state)
