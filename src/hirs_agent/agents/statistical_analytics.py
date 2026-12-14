"""Specialist for raster statistics, file inspection, and time-series analysis."""

from langchain_core.messages import AIMessage

from hirs_agent.agents.prompts import STATISTICAL_ANALYTICS_PROMPT
from hirs_agent.agents.react import create_step_record, run_react_loop
from hirs_agent.llm.openai_compatible import get_chat_model
from hirs_agent.mcp.client import get_tools_by_categories
from hirs_agent.settings import active_settings
from hirs_agent.workflow.state import AgentState

AGENT_NAME = "statistical_analytics_agent"
CATEGORIES = ["SAA"]


async def statistical_analytics_agent(state: AgentState) -> dict:
    settings = active_settings()
    messages = state.get("messages", [])
    original_count = len(messages)
    tools = get_tools_by_categories(CATEGORIES)
    prompt = STATISTICAL_ANALYTICS_PROMPT.format(question=state.get("question", ""))
    try:
        generated = await run_react_loop(
            get_chat_model(settings, "worker"), tools, messages, prompt,
            max_iterations=settings.runtime.get("workflow", {}).get("max_react_iterations", 5),
        )
        updated = messages + generated
    except Exception as exc:
        updated = messages + [AIMessage(content=f"Statistical analytics error: {exc}")]
    step = create_step_record(AGENT_NAME, "Inspect data or compute statistical evidence", updated, original_count)
    return {"messages": updated[original_count:], "trace": [step]}
