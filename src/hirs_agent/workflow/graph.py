"""LangGraph workflow assembly and one-query execution helper."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.graph import END, StateGraph

from hirs_agent.agents.physical_retrieval import physical_retrieval_agent
from hirs_agent.agents.statistical_analytics import statistical_analytics_agent
from hirs_agent.agents.surface_parsing import surface_parsing_agent
from hirs_agent.agents.supervisor import supervisor_agent
from hirs_agent.mcp.client import close_mcp_client, init_mcp_client
from hirs_agent.settings import Settings, set_active_settings
from hirs_agent.workflow.state import AgentState
from hirs_agent.workflow.tracing import init_step_logger


def build_workflow():
    workflow = StateGraph(AgentState)
    workflow.add_node("supervisor", supervisor_agent)
    workflow.add_node("surface_parsing_agent", surface_parsing_agent)
    workflow.add_node("physical_retrieval_agent", physical_retrieval_agent)
    workflow.add_node("statistical_analytics_agent", statistical_analytics_agent)
    workflow.set_entry_point("supervisor")
    workflow.add_conditional_edges(
        "supervisor",
        lambda state: state.get("next", "END"),
        {
            "surface_parsing_agent": "surface_parsing_agent",
            "physical_retrieval_agent": "physical_retrieval_agent",
            "statistical_analytics_agent": "statistical_analytics_agent",
            "END": END,
        },
    )
    for worker in ("surface_parsing_agent", "physical_retrieval_agent", "statistical_analytics_agent"):
        workflow.add_edge(worker, "supervisor")
    return workflow.compile()


def _extract_result(states: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"final": None, "task_mode": None, "trace": [], "question": None}
    for state in states:
        for value in state.values():
            if not isinstance(value, dict):
                continue
            for key in result:
                if value.get(key) is not None:
                    if key == "trace":
                        result[key].extend(value[key])
                    else:
                        result[key] = value[key]
    return result


async def run_query(question: str, settings: Settings) -> dict[str, Any]:
    """Run a single query and persist a structured trace in ``runtime/traces``."""
    set_active_settings(settings)
    question_id = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
    logger = init_step_logger(settings.trace_dir)
    data_path = str(settings.data_root) if settings.data_root else None
    logger.start_question(question_id, question, data_path=data_path)
    prompt = question if not data_path else f"{question}\n\nConfigured data root: {data_path}"
    states: list[dict[str, Any]] = []
    try:
        await init_mcp_client(settings)
        app = build_workflow()
        async for state in app.astream(
            {"messages": [HumanMessage(content=prompt)]},
            {"recursion_limit": settings.runtime.get("workflow", {}).get("recursion_limit", 50)},
        ):
            states.append(state)
        result = _extract_result(states)
        logger.finish_question(final_answer=result["final"], raw_final=result["final"])
        result["trace_path"] = str(settings.trace_dir / f"question_{question_id}.json")
        return result
    except Exception as exc:
        logger.finish_question(error=str(exc))
        raise
    finally:
        await close_mcp_client()
        set_active_settings(None)
