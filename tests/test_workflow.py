import asyncio

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from hirs_agent.agents.react import create_step_record, run_react_loop
from hirs_agent.agents.supervisor import _parse_agent_name, supervisor_agent
from hirs_agent.llm.openai_compatible import set_llm_override
from hirs_agent.settings import load_settings, set_active_settings
from hirs_agent.workflow.state import StepRecord, ToolOutputRecord
from hirs_agent.workflow.tracing import init_step_logger


class FailingTool:
    name = "unstable_tool"
    description = "Always fails for retry testing."

    async def ainvoke(self, arguments):
        raise RuntimeError("expected failure")


class RepeatingLLM:
    def __init__(self):
        self.calls = 0

    async def ainvoke(self, messages):
        self.calls += 1
        return AIMessage(content='<tool_call>{"name":"unstable_tool","arguments":{"x":1}}</tool_call>')


def test_react_limits_error_retries():
    llm = RepeatingLLM()
    messages = asyncio.run(
        run_react_loop(
            llm,
            [FailingTool()],
            [HumanMessage(content="test")],
            "Use the tool.",
            max_iterations=8,
            max_error_retries=2,
        )
    )
    assert llm.calls == 3
    assert len([message for message in messages if getattr(message, "name", None) == "unstable_tool"]) == 2


def test_supervisor_routes_keywords_to_matching_worker():
    assert _parse_agent_name("calculate ndvi") == "surface_parsing_agent"
    assert _parse_agent_name("thermal inversion") == "physical_retrieval_agent"
    assert _parse_agent_name("compute a trend") == "statistical_analytics_agent"


class SupervisorLLM:
    def invoke(self, messages):
        prompt = messages[0].content
        if "Classify" in prompt:
            return AIMessage(content="MCQ")
        return AIMessage(content="statistical_analytics_agent")


def test_supervisor_mock_routes_and_writes_trace(tmp_path):
    settings = load_settings()
    logger = init_step_logger(tmp_path)
    logger.start_question("mock", "Which trend is correct?")
    set_active_settings(settings)
    set_llm_override("supervisor", SupervisorLLM())
    try:
        output = supervisor_agent({"messages": [HumanMessage(content="Which trend is correct?")]})
        logger.finish_question()
    finally:
        set_llm_override("supervisor", None)
        set_active_settings(None)
    assert output["next"] == "statistical_analytics_agent"
    assert (tmp_path / "question_mock.json").is_file()


def test_open_ended_task_routes_and_finishes_with_tool_evidence():
    class LLM:
        def invoke(self, messages):
            prompt = messages[0].content
            if prompt.startswith("Classify"):
                return AIMessage(content="TASK")
            if "Output exactly one name" in prompt:
                if "[ok] get_filelist: red.tif" in prompt:
                    return AIMessage(content="END")
                return AIMessage(content="statistical_analytics_agent")
            assert "[ok] get_filelist: red.tif" in prompt
            assert "ANSWER:X" not in prompt
            return AIMessage(content="Found red.tif.")

    set_llm_override("supervisor", LLM())
    try:
        start = supervisor_agent({"messages": [HumanMessage(content="List the local raster files.")]})
        assert start["task_mode"] == "task"
        assert start["next"] == "statistical_analytics_agent"
        step = StepRecord(
            start["next"], "List files", tool_outputs=[ToolOutputRecord("get_filelist", "red.tif")]
        )
        end = supervisor_agent({**start, "trace": [step]})
        assert end["next"] == "END"
        assert end["final"] == "Found red.tif."
    finally:
        set_llm_override("supervisor", None)


def test_structured_tool_failure_is_passed_to_the_next_specialist_as_feedback():
    class UnavailableTool:
        name = "detect"
        description = "Detect objects."
        args_schema = {"properties": {"path": {"type": "string"}}, "required": ["path"]}

        async def ainvoke(self, arguments):
            return '{"status":"unavailable","message":"Provider is disabled."}'

    class WorkerLLM:
        async def ainvoke(self, messages):
            if len(messages) == 2:
                assert "path*: string" in messages[0].content
                return AIMessage(content='<tool_call>{"name":"detect","arguments":{"path":"a.tif"}}</tool_call>')
            assert isinstance(messages[-1], HumanMessage)
            assert "[error] detect" in messages[-1].content
            return AIMessage(content="Detection blocked.")

    question = HumanMessage(content="Find objects in a.tif.")
    messages = asyncio.run(run_react_loop(WorkerLLM(), [UnavailableTool()], [question], "Detect objects."))
    step = create_step_record("surface_parsing_agent", "Detect objects", [question, *messages], 1)
    assert step.tool_outputs[0].status == "error"
    assert step.evidence == "Detection blocked."

    class NextWorkerLLM:
        async def ainvoke(self, messages):
            assert not any(isinstance(message, ToolMessage) for message in messages)
            assert any("[error] detect" in message.content for message in messages)
            return AIMessage(content="The previous tool did not produce detections.")

    asyncio.run(run_react_loop(NextWorkerLLM(), [], [question, *messages], "Review previous outputs."))
