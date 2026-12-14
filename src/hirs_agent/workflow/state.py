"""
Agent State 定义

用于 LangGraph 的状态管理，支持结构化执行轨迹记录
"""

from __future__ import annotations
from typing import TypedDict, List, Dict, Any, Optional, Annotated
from dataclasses import dataclass, field
import operator
from langchain_core.messages import BaseMessage


@dataclass
class ToolCallRecord:
    """工具调用记录"""
    tool_name: str
    args: Dict[str, Any]


@dataclass
class ToolOutputRecord:
    """工具输出记录"""
    tool_name: str
    output: Any
    status: str = "ok"      # ok / error
    error: Optional[str] = None


@dataclass
class StepRecord:
    """单步执行记录"""
    agent: str                        # surface_parsing_agent / physical_retrieval_agent / statistical_analytics_agent
    intent: str                       # 本步意图（短描述）
    tool_calls: List[ToolCallRecord] = field(default_factory=list)
    tool_outputs: List[ToolOutputRecord] = field(default_factory=list)
    evidence: str = ""                # 本步可用于 MCQ 判别的关键证据


class AgentState(TypedDict, total=False):
    """
    多智能体系统的共享状态

    Attributes:
        messages: LangGraph 消息列表，自动追加
        next: Supervisor 路由决策（worker name / END）
        task_mode: Task mode: "mcq", "task", or "chat"
        question: 原始题面（含选项，用于最终答案生成）
        trace: 执行轨迹，每个 worker 执行后追加 StepRecord
        final: 最终输出（ANSWER:X + reasoning）
    """
    # LangGraph 消息追加
    messages: Annotated[List[BaseMessage], operator.add]

    # Supervisor 路由决策
    next: str                         # 3 workers / END
    task_mode: str                    # "mcq" / "task" / "chat"

    # 评测输入
    question: str                     # 原始题面（含选项）

    # 执行轨迹（自动追加）
    trace: Annotated[List[StepRecord], operator.add]

    # 最终输出
    final: str                        # ANSWER:X + reasoning
