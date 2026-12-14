"""Specialist for local perception and spectral-index tools."""

from langchain_core.messages import AIMessage

from hirs_agent.agents.prompts import SURFACE_PARSING_PROMPT
from hirs_agent.agents.react import create_step_record, run_react_loop
from hirs_agent.llm.openai_compatible import get_chat_model
from hirs_agent.mcp.client import get_tools_by_categories
from hirs_agent.settings import active_settings
from hirs_agent.workflow.state import AgentState

AGENT_NAME = "surface_parsing_agent"
CATEGORIES = ["SPA"]


async def surface_parsing_agent(state: AgentState) -> dict:
    settings = active_settings()
    messages = state.get("messages", [])
    original_count = len(messages)
    tools = get_tools_by_categories(CATEGORIES)
    prompt = SURFACE_PARSING_PROMPT.format(question=state.get("question", ""))
    try:
        generated = await run_react_loop(
            get_chat_model(settings, "worker"), tools, messages, prompt,
            max_iterations=settings.runtime.get("workflow", {}).get("max_react_iterations", 5),
        )
        updated = messages + generated
    except Exception as exc:
        updated = messages + [AIMessage(content=f"Surface parsing error: {exc}")]
    step = create_step_record(AGENT_NAME, "Parse land-surface features or calculate an index", updated, original_count)
    return {"messages": updated[original_count:], "trace": [step]}
