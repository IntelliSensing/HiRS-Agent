"""Supervisor node for task classification, routing, and final answers."""

from langchain_core.messages import AIMessage, HumanMessage

from hirs_agent.agents.prompts import (
    CHAT_PROMPT,
    FINAL_ANSWER_PROMPT,
    MCQ_OUTPUT,
    ROUTING_PROMPT,
    TASK_MODE_PROMPT,
    TASK_OUTPUT,
    extract_user_question,
    format_trace_evidence,
    format_trace_summary,
)
from hirs_agent.llm.openai_compatible import get_chat_model
from hirs_agent.settings import active_settings
from hirs_agent.workflow.state import AgentState
from hirs_agent.workflow.tracing import get_step_logger

WORKERS = {
    "surface_parsing_agent",
    "physical_retrieval_agent",
    "statistical_analytics_agent",
}


def supervisor_agent(state: AgentState) -> dict:
    settings = active_settings()
    llm = get_chat_model(settings, "supervisor")
    messages = state.get("messages", [])
    trace = state.get("trace", [])
    task_mode = state.get("task_mode")
    question = state.get("question") or extract_user_question(messages)
    logger = get_step_logger()

    if task_mode is None:
        mode_prompt = TASK_MODE_PROMPT.format(question=question)
        mode_text = str(llm.invoke([HumanMessage(content=mode_prompt)]).content).strip().strip("`.").lower()
        task_mode = mode_text if mode_text in {"mcq", "chat", "task"} else "task"
        if logger:
            logger.log_supervisor_step("task_mode_detection", task_mode=task_mode, llm_input=mode_prompt, llm_output=mode_text)
        if task_mode == "chat":
            prompt = CHAT_PROMPT.format(question=question)
            answer = str(llm.invoke([HumanMessage(content=prompt)]).content)
            if logger:
                logger.log_supervisor_step("chat_response", routing_decision="END", llm_input=prompt, llm_output=answer)
            return {"task_mode": task_mode, "question": question, "final": answer, "messages": [AIMessage(content=answer)], "next": "END"}
    force_end = len(trace) >= 5 and len({step.agent for step in trace[-3:]}) == 1
    routing_prompt = ROUTING_PROMPT.format(question=question, trace_summary=format_trace_summary(trace))
    decision = "end" if force_end else str(llm.invoke([HumanMessage(content=routing_prompt)]).content).strip().strip("`.").lower()
    context = {"task_mode": task_mode, "question": question}
    if decision == "end":
        final_prompt = FINAL_ANSWER_PROMPT.format(
            question=question,
            trace_evidence=format_trace_evidence(trace),
            output_instructions=MCQ_OUTPUT if task_mode == "mcq" else TASK_OUTPUT,
        )
        answer = str(llm.invoke([HumanMessage(content=final_prompt)]).content)
        if logger:
            logger.log_supervisor_step("final_answer", routing_decision="END", llm_input=final_prompt, llm_output=answer)
        return {**context, "final": answer, "messages": [AIMessage(content=answer)], "next": "END"}
    next_agent = _parse_agent_name(decision)
    if logger:
        logger.log_supervisor_step("routing", routing_decision=next_agent, llm_input=routing_prompt, llm_output=decision)
    return {**context, "next": next_agent}


def _parse_agent_name(response: str) -> str:
    for agent in WORKERS:
        if agent in response:
            return agent
    if any(word in response.lower() for word in ("surface", "index", "segment", "perception", "ndvi", "ndwi", "tvdi")):
        return "surface_parsing_agent"
    if any(word in response.lower() for word in ("physical", "inversion", "temperature", "thermal", "turbidity", "sea ice", "lst")):
        return "physical_retrieval_agent"
    return "statistical_analytics_agent"
