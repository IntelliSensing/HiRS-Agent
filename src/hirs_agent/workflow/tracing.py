"""
Structured Step Logger for Multi-Agent RS System.

Captures detailed execution trace for each question:
- Supervisor decisions (task_mode, routing)
- Worker agent executions (tool calls, outputs, evidence)
- Timestamps and durations
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field, asdict


@dataclass
class ToolCallLog:
    """Log entry for a single tool call."""
    tool_name: str
    arguments: Dict[str, Any]
    output: Optional[str] = None
    status: str = "pending"  # pending, success, error
    error_message: Optional[str] = None
    duration_ms: Optional[float] = None


@dataclass
class StepLog:
    """Log entry for a single execution step."""
    step_number: int
    timestamp: str
    node: str  # supervisor, surface_parsing_agent, physical_retrieval_agent, statistical_analytics_agent
    action: str  # task_mode_detection, routing, tool_execution, final_answer

    # For supervisor
    routing_decision: Optional[str] = None
    task_mode: Optional[str] = None

    # For workers
    tool_calls: List[ToolCallLog] = field(default_factory=list)
    evidence: Optional[str] = None
    intent: Optional[str] = None

    # Raw LLM outputs
    llm_input: Optional[str] = None
    llm_output: Optional[str] = None

    duration_ms: Optional[float] = None


@dataclass
class QuestionLog:
    """Complete log for a single question."""
    question_id: str
    question_text: str
    data_path: Optional[str] = None
    choices: Optional[List[str]] = None
    task_mode: Optional[str] = None

    execution_trace: List[StepLog] = field(default_factory=list)

    final_answer: Optional[str] = None
    raw_final: Optional[str] = None

    start_time: Optional[str] = None
    end_time: Optional[str] = None
    total_duration_seconds: Optional[float] = None
    total_steps: int = 0

    error: Optional[str] = None


class StepLogger:
    """
    Logger for capturing detailed execution trace.

    Usage:
        logger = StepLogger(output_dir)
        logger.start_question(question_id, question_text, choices)

        # In supervisor
        logger.log_supervisor_step(action, routing_decision, task_mode, llm_output)

        # In worker
        logger.log_worker_step(agent_name, tool_calls, evidence)

        logger.finish_question(final_answer, raw_final)
        logger.save()
    """

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.current_question: Optional[QuestionLog] = None
        self.all_questions: List[QuestionLog] = []
        self._step_counter = 0
        self._step_start_time: Optional[datetime] = None

    def start_question(
        self,
        question_id: str,
        question_text: str,
        data_path: str = None,
        choices: List[str] = None
    ):
        """Start logging a new question."""
        self.current_question = QuestionLog(
            question_id=question_id,
            question_text=question_text[:500],  # Truncate for readability
            data_path=data_path,
            choices=choices,
            start_time=datetime.now().isoformat(),
            execution_trace=[]
        )
        self._step_counter = 0
        print(f"[LOG] Started question {question_id}")

    def _create_step(self, node: str, action: str) -> StepLog:
        """Create a new step log entry."""
        self._step_counter += 1
        self._step_start_time = datetime.now()
        return StepLog(
            step_number=self._step_counter,
            timestamp=datetime.now().isoformat(),
            node=node,
            action=action
        )

    def log_supervisor_step(
        self,
        action: str,  # "task_mode_detection", "routing", "final_answer"
        routing_decision: str = None,
        task_mode: str = None,
        llm_input: str = None,
        llm_output: str = None
    ):
        """Log a supervisor decision step."""
        if not self.current_question:
            return

        step = self._create_step("supervisor", action)
        step.routing_decision = routing_decision
        step.task_mode = task_mode
        step.llm_input = llm_input[:500] if llm_input else None
        step.llm_output = llm_output[:500] if llm_output else None

        if self._step_start_time:
            step.duration_ms = (datetime.now() - self._step_start_time).total_seconds() * 1000

        self.current_question.execution_trace.append(step)

        # Update question-level task_mode
        if task_mode:
            self.current_question.task_mode = task_mode

        print(f"[LOG] Step {step.step_number}: supervisor/{action} -> {routing_decision or task_mode or 'N/A'}")

    def log_worker_step(
        self,
        agent_name: str,
        intent: str = None,
        tool_calls: List[Dict] = None,
        tool_outputs: List[Dict] = None,
        evidence: str = None,
        llm_output: str = None
    ):
        """Log a worker agent execution step."""
        if not self.current_question:
            return

        step = self._create_step(agent_name, "tool_execution")
        step.intent = intent
        step.evidence = evidence[:500] if evidence else None
        step.llm_output = llm_output[:500] if llm_output else None

        # Convert tool calls to log format
        if tool_calls:
            for i, tc in enumerate(tool_calls):
                tool_log = ToolCallLog(
                    tool_name=tc.get('tool_name', 'unknown'),
                    arguments=tc.get('args', {})
                )

                # Match with output if available
                if tool_outputs and i < len(tool_outputs):
                    to = tool_outputs[i]
                    tool_log.output = str(to.get('output', ''))[:300]
                    tool_log.status = to.get('status', 'unknown')
                    tool_log.error_message = to.get('error')

                step.tool_calls.append(tool_log)

        if self._step_start_time:
            step.duration_ms = (datetime.now() - self._step_start_time).total_seconds() * 1000

        self.current_question.execution_trace.append(step)

        tools_summary = ", ".join([tc.tool_name for tc in step.tool_calls]) if step.tool_calls else "no tools"
        print(f"[LOG] Step {step.step_number}: {agent_name} -> {tools_summary}")

    def finish_question(
        self,
        final_answer: str = None,
        raw_final: str = None,
        error: str = None
    ):
        """Finish logging the current question."""
        if not self.current_question:
            return

        self.current_question.final_answer = final_answer
        self.current_question.raw_final = raw_final[:1000] if raw_final else None
        self.current_question.error = error
        self.current_question.end_time = datetime.now().isoformat()
        self.current_question.total_steps = self._step_counter

        # Calculate duration
        if self.current_question.start_time:
            start = datetime.fromisoformat(self.current_question.start_time)
            end = datetime.fromisoformat(self.current_question.end_time)
            self.current_question.total_duration_seconds = (end - start).total_seconds()

        self.all_questions.append(self.current_question)

        print(f"[LOG] Finished question {self.current_question.question_id}: "
              f"{self._step_counter} steps, answer={final_answer}")

        # Save incrementally
        self._save_current_question()

        self.current_question = None

    def _save_current_question(self):
        """Save the current question log to a separate file."""
        if not self.current_question:
            return

        q = self.current_question
        filename = f"question_{q.question_id}.json"
        filepath = self.output_dir / filename

        # Convert to dict (handle dataclass nesting)
        def to_dict(obj):
            if hasattr(obj, '__dataclass_fields__'):
                return {k: to_dict(v) for k, v in asdict(obj).items()}
            elif isinstance(obj, list):
                return [to_dict(item) for item in obj]
            elif isinstance(obj, dict):
                return {k: to_dict(v) for k, v in obj.items()}
            return obj

        data = to_dict(q)

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def save_summary(self):
        """Save summary of all questions."""
        summary = {
            "total_questions": len(self.all_questions),
            "questions": []
        }

        for q in self.all_questions:
            summary["questions"].append({
                "question_id": q.question_id,
                "task_mode": q.task_mode,
                "final_answer": q.final_answer,
                "total_steps": q.total_steps,
                "duration_seconds": q.total_duration_seconds,
                "error": q.error
            })

        # Statistics
        answered = sum(1 for q in self.all_questions if q.final_answer and q.final_answer in "ABCD")
        errors = sum(1 for q in self.all_questions if q.error)
        avg_steps = sum(q.total_steps for q in self.all_questions) / len(self.all_questions) if self.all_questions else 0

        summary["statistics"] = {
            "answered": answered,
            "errors": errors,
            "average_steps": round(avg_steps, 2)
        }

        filepath = self.output_dir / "summary.json"
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        print(f"[LOG] Saved summary to {filepath}")


# Global logger instance
_step_logger: Optional[StepLogger] = None


def init_step_logger(output_dir: Path) -> StepLogger:
    """Initialize the global step logger."""
    global _step_logger
    _step_logger = StepLogger(output_dir)
    return _step_logger


def get_step_logger() -> Optional[StepLogger]:
    """Get the global step logger."""
    return _step_logger
