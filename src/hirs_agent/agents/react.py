"""
Worker Agent 基础工具函数

提供 trace 记录的通用功能，以及自定义工具调用解析
"""

import re
import json
from typing import List, Any, Dict, Optional, Tuple
from langchain_core.messages import AIMessage, ToolMessage, HumanMessage, SystemMessage
from hirs_agent.workflow.state import StepRecord, ToolCallRecord, ToolOutputRecord
from hirs_agent.workflow.tracing import get_step_logger


def smart_truncate_output(output: Any, max_len: int = 3000) -> str:
    """
    智能截断工具输出，尽量保留关键信息。

    策略：
    1. 列表类型：保留前N个和后M个元素，中间用省略号
    2. 字典类型：保留完整结构，截断值
    3. 数值结果：完整保留（通常很短）
    4. 字符串：保留头尾，中间截断

    Args:
        output: 工具输出（任意类型）
        max_len: 最大字符长度

    Returns:
        截断后的字符串
    """
    # 如果是 MCP 工具返回的列表格式，提取文本内容
    if isinstance(output, list) and len(output) > 0:
        if isinstance(output[0], dict) and 'type' in output[0] and 'text' in output[0]:
            # MCP 格式: [{"type": "text", "text": "..."}]
            output = output[0].get('text', str(output))

    # 尝试解析为 JSON
    if isinstance(output, str):
        try:
            parsed = json.loads(output)
            output = parsed
        except (json.JSONDecodeError, TypeError):
            pass

    # 处理列表类型（如文件列表）
    if isinstance(output, list):
        total = len(output)
        if total <= 20:
            # 列表较短，完整保留
            result = json.dumps(output, ensure_ascii=False)
        else:
            # 列表较长，保留前10个和后5个
            head = output[:10]
            tail = output[-5:]
            result = json.dumps(head, ensure_ascii=False)
            result = result[:-1]  # 移除末尾的 ]
            result += f', "... ({total - 15} items omitted) ...", '
            result += json.dumps(tail, ensure_ascii=False)[1:]  # 移除开头的 [

        if len(result) <= max_len:
            return f"[{total} items] {result}"
        # 如果还是太长，进一步截断
        return f"[{total} items] {result[:max_len-50]}... [truncated, see first 10 and last 5 items]"

    # 处理字典类型（如统计结果）
    if isinstance(output, dict):
        result = json.dumps(output, ensure_ascii=False, indent=None)
        if len(result) <= max_len:
            return result
        # 尝试只保留关键字段
        key_fields = ['result', 'value', 'mean', 'slope', 'trend', 'count', 'sum', 'output', 'data']
        summary = {}
        for key in key_fields:
            if key in output:
                val = output[key]
                if isinstance(val, (int, float, str)) or (isinstance(val, list) and len(val) <= 10):
                    summary[key] = val
        if summary:
            return f"{{summary: {json.dumps(summary, ensure_ascii=False)}, ... other fields truncated}}"
        return result[:max_len] + "... [truncated]"

    # 处理数值类型
    if isinstance(output, (int, float)):
        return str(output)

    # 处理字符串类型
    output_str = str(output)
    if len(output_str) <= max_len:
        return output_str

    # 保留头部和尾部
    head_len = int(max_len * 0.7)
    tail_len = int(max_len * 0.2)
    return f"{output_str[:head_len]}\n... [{len(output_str) - head_len - tail_len} chars truncated] ...\n{output_str[-tail_len:]}"


def parse_tool_calls_from_text(text: str) -> List[Dict[str, Any]]:
    """
    从文本中解析 <tool_call> XML 标签格式的工具调用。

    Args:
        text: LLM 输出的文本

    Returns:
        工具调用列表，每个元素包含 name 和 arguments
    """
    tool_calls = []

    # 匹配 <tool_call>...</tool_call> 标签，捕获标签之间的所有内容
    pattern = r'<tool_call>\s*(.*?)\s*</tool_call>'
    matches = re.findall(pattern, text, re.DOTALL)

    for match in matches:
        try:
            # 清理并提取 JSON
            content = match.strip()

            # 找到 JSON 对象的起始和结束位置（处理嵌套大括号）
            if not content.startswith('{'):
                continue

            # 使用括号计数法找到完整的 JSON
            brace_count = 0
            json_end = -1
            for i, char in enumerate(content):
                if char == '{':
                    brace_count += 1
                elif char == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        json_end = i + 1
                        break

            if json_end == -1:
                print(f">>> Warning: Unbalanced braces in tool call")
                continue

            json_str = content[:json_end]
            tool_data = json.loads(json_str)

            if 'name' in tool_data:
                tool_calls.append({
                    'name': tool_data['name'],
                    'arguments': tool_data.get('arguments', {})
                })
                print(f">>>   Parsed tool call: {tool_data['name']}")
        except json.JSONDecodeError as e:
            print(f">>> Warning: Failed to parse tool call JSON: {e}")
            print(f">>>   Content was: {match[:200]}...")
            continue

    return tool_calls


async def execute_tool_calls(
    tool_calls: List[Dict[str, Any]],
    tools: List[Any]
) -> List[Dict[str, Any]]:
    """
    执行工具调用并返回结果。

    Args:
        tool_calls: 解析出的工具调用列表
        tools: 可用工具列表

    Returns:
        工具执行结果列表
    """
    # 构建工具名称到工具的映射
    tool_map = {}
    for tool in tools:
        tool_name = tool.name if hasattr(tool, 'name') else str(tool)
        tool_map[tool_name] = tool

    available_tools_str = ", ".join(tool_map.keys())

    results = []
    for tc in tool_calls:
        tool_name = tc['name']
        args = tc['arguments']

        if tool_name not in tool_map:
            error_msg = f"ERROR: Tool '{tool_name}' is NOT available! You can ONLY use these tools: [{available_tools_str}]. Please use one of the available tools instead."
            print(f">>>   {error_msg}")
            results.append({
                'tool_name': tool_name,
                'output': error_msg,
                'status': 'error'
            })
            continue

        tool = tool_map[tool_name]
        try:
            print(f">>>   Executing tool: {tool_name}")
            # 使用 ainvoke 异步调用工具
            output = await tool.ainvoke(args)
            status = "error" if _is_tool_diagnostic(output) else "ok"
            results.append({
                'tool_name': tool_name,
                'output': output,
                'status': status,
            })
        except Exception as e:
            error_msg = f"Error executing {tool_name}: {str(e)}"
            print(f">>>   {error_msg}")
            results.append({
                'tool_name': tool_name,
                'output': error_msg,
                'status': 'error'
            })

    return results


def _is_tool_diagnostic(output: Any) -> bool:
    if isinstance(output, str):
        try:
            output = json.loads(output)
        except ValueError:
            return output.strip().lower().startswith(("error:", "error executing "))
    return isinstance(output, dict) and output.get("status") in ("error", "failed", "unavailable")


async def run_react_loop(
    llm,
    tools: List[Any],
    messages: List,
    system_prompt: str,
    max_iterations: int = 5,
    max_error_retries: int = 2,
) -> List:
    """
    运行自定义 ReAct 循环，手动解析 <tool_call> 标签并执行工具。

    Args:
        llm: LLM 实例
        tools: 可用工具列表
        messages: 输入消息列表
        system_prompt: 系统提示
        max_iterations: 最大迭代次数

    Returns:
        更新后的消息列表
    """
    # 构建工具描述
    tool_descriptions = []
    for tool in tools:
        name = tool.name if hasattr(tool, 'name') else str(tool)
        desc = tool.description if hasattr(tool, 'description') else "No description"
        # 获取参数 schema
        schema = ""
        args_schema = getattr(tool, 'args_schema', None)
        if args_schema:
            if isinstance(args_schema, dict):
                schema_dict = args_schema
            else:
                schema_method = getattr(args_schema, 'model_json_schema', None) or args_schema.schema
                schema_dict = schema_method()
            props = schema_dict.get('properties', {})
            required = schema_dict.get('required', [])
            params = []
            for param_name, param_info in props.items():
                param_type = param_info.get('type', 'any')
                param_desc = param_info.get('description', '')
                req_mark = '*' if param_name in required else ''
                params.append(f"    - {param_name}{req_mark}: {param_type} - {param_desc}")
            if params:
                schema = "\n  Parameters (* = required):\n" + "\n".join(params)
        tool_descriptions.append(f"- {name}: {desc}{schema}")

    tool_desc_str = "\n".join(tool_descriptions)
    tool_names = [tool.name if hasattr(tool, 'name') else str(tool) for tool in tools]
    tool_names_str = ", ".join(tool_names)

    # 构建完整的系统提示，包含工具调用格式说明
    full_system_prompt = f"""{system_prompt}

# Tools

**CRITICAL: You can ONLY call these tools: [{tool_names_str}]**
**Do NOT call any other tools - they are not available to you!**

Available tools:
{tool_desc_str}

To call a tool, use the following XML format:
<tool_call>
{{"name": "tool_name", "arguments": {{"arg1": "value1", "arg2": "value2"}}}}
</tool_call>

# Tool Use and Handoff

- Ground input paths and measured values in the request, confirmed metadata, or successful tool outputs. Resolve input filenames to absolute paths using a known directory. Follow the tool schema for relative output paths when requested.
- Use a raster path for file-based operations. Extract numerical values first when the next tool expects numbers. Call a dependent tool only after its inputs are available.
- Treat failed or unavailable outputs as diagnostics. Correct the arguments when the diagnostic identifies a fix. Otherwise, report the missing prerequisite and which specialist can help.
- Reuse successful results. Continue only while work remains in your specialty. When done, return a concise evidence summary for the OA with the actual results or exact blocker. Leave the final answer to the OA.
"""

    # 初始化对话
    current_messages = [SystemMessage(content=full_system_prompt)]

    # 添加原有消息（跳过系统消息），过滤掉其他agent的tool_call标签避免混淆
    tool_call_pattern = re.compile(r'<tool_call>.*?</tool_call>', re.DOTALL)
    for msg in messages:
        if isinstance(msg, SystemMessage):
            continue
        # 过滤AIMessage中的tool_call标签，直接删除而非替换为占位符
        # （占位符会导致LLM复制输出无效内容）
        if isinstance(msg, ToolMessage):
            current_messages.append(HumanMessage(content=_tool_feedback(msg)))
        elif isinstance(msg, AIMessage) and msg.content:
            filtered_content = tool_call_pattern.sub('', msg.content).strip()
            # 如果删除tool_call后还有内容，保留该消息
            if filtered_content:
                current_messages.append(AIMessage(content=filtered_content))
            # 否则跳过空消息
        else:
            current_messages.append(msg)

    output_messages = []
    executed_calls = set()  # 记录已成功执行的工具调用，防止重复
    error_retry_count = {}  # 记录工具错误重试次数: {call_key: count}
    max_error_retries = max(0, max_error_retries)

    for iteration in range(max_iterations):
        print(f">>>   ReAct iteration {iteration + 1}/{max_iterations}")

        # 调用 LLM
        try:
            response = await llm.ainvoke(current_messages)
        except Exception as e:
            error_msg = f"LLM invocation error: {str(e)}"
            print(f">>>   {error_msg}")
            output_messages.append(AIMessage(content=error_msg))
            break

        response_text = response.content if hasattr(response, 'content') else str(response)
        output_messages.append(AIMessage(content=response_text))
        current_messages.append(AIMessage(content=response_text))

        # 解析工具调用
        tool_calls = parse_tool_calls_from_text(response_text)

        if not tool_calls:
            # 没有工具调用，结束循环
            print(f">>>   No tool calls found, ending loop")
            break

        print(f">>>   Found {len(tool_calls)} tool call(s)")

        # 过滤重复调用（成功的调用不再重复，失败的调用允许重试最多2次）
        new_tool_calls = []
        for tc in tool_calls:
            call_key = (tc['name'], json.dumps(tc['arguments'], sort_keys=True))

            # 如果这个调用已经成功执行过，跳过
            if call_key in executed_calls:
                print(f">>>   Skipping already successful call: {tc['name']}")
                continue

            # 如果这个调用之前失败过，检查重试次数
            retry_count = error_retry_count.get(call_key, 0)
            if retry_count >= max_error_retries:
                print(f">>>   Skipping call {tc['name']} - exceeded {max_error_retries} error retries")
                continue

            new_tool_calls.append(tc)

        if not new_tool_calls:
            print(f">>>   All tool calls are duplicates or exceeded retries, ending loop")
            break

        # 执行工具
        results = await execute_tool_calls(new_tool_calls, tools)

        # 更新执行状态
        for i, result in enumerate(results):
            tc = new_tool_calls[i]
            call_key = (tc['name'], json.dumps(tc['arguments'], sort_keys=True))

            if result['status'] == 'ok':
                # 成功：标记为已执行，防止重复
                executed_calls.add(call_key)
            else:
                # 失败：增加重试计数
                error_retry_count[call_key] = error_retry_count.get(call_key, 0) + 1
                print(f">>>   Tool {tc['name']} error, retry count: {error_retry_count[call_key]}/{max_error_retries}")

        # 构建工具响应消息
        tool_response_parts = []
        for result in results:
            output = result['output']
            output_str = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, default=str)
            tool_message = ToolMessage(
                content=output_str,
                name=result['tool_name'],
                tool_call_id=f"call_{iteration}_{result['tool_name']}",
                status="success" if result['status'] == "ok" else "error",
            )
            output_messages.append(tool_message)
            tool_response_parts.append(_tool_feedback(tool_message))

        # 将工具响应添加到对话
        tool_response_text = "\n".join(tool_response_parts)
        current_messages.append(HumanMessage(content=tool_response_text))

    return output_messages


def _tool_feedback(message: ToolMessage) -> str:
    # Text-based calls have no corresponding native OpenAI tool call ID.
    status = "error" if message.status == "error" else "ok"
    return f"<tool_response>\n[{status}] {message.name}: {message.content}\n</tool_response>"


def extract_tool_records(messages: List) -> tuple[List[ToolCallRecord], List[ToolOutputRecord]]:
    """
    从 messages 中提取工具调用和输出记录。

    支持两种格式：
    1. LangChain 原生 tool_calls 字段
    2. <tool_call> XML 标签格式（从文本中解析）

    Args:
        messages: LangChain 消息列表

    Returns:
        (tool_calls, tool_outputs) 元组
    """
    tool_calls = []
    tool_outputs = []

    for msg in messages:
        # 提取工具调用 - 优先使用原生 tool_calls
        if isinstance(msg, AIMessage):
            if hasattr(msg, 'tool_calls') and msg.tool_calls:
                for tc in msg.tool_calls:
                    tool_calls.append(ToolCallRecord(
                        tool_name=tc.get('name', 'unknown'),
                        args=tc.get('args', {})
                    ))
            # 如果没有原生 tool_calls，尝试从文本中解析
            elif msg.content:
                parsed_calls = parse_tool_calls_from_text(msg.content)
                for tc in parsed_calls:
                    tool_calls.append(ToolCallRecord(
                        tool_name=tc.get('name', 'unknown'),
                        args=tc.get('arguments', {})
                    ))

        # 提取工具输出
        if isinstance(msg, ToolMessage):
            tool_name = msg.name if hasattr(msg, 'name') else 'unknown'
            content = msg.content

            is_error = msg.status == "error" or _is_tool_diagnostic(content)

            tool_outputs.append(ToolOutputRecord(
                tool_name=tool_name,
                output=content,
                status="error" if is_error else "ok",
                error=str(content)[:200] if is_error else None
            ))

    return tool_calls, tool_outputs


def extract_evidence(messages: List, max_len: int = 500) -> str:
    """
    从 messages 中提取关键证据（最后的工具输出摘要）。

    Args:
        messages: LangChain 消息列表
        max_len: 最大长度

    Returns:
        证据字符串
    """
    evidence_parts = []

    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            summary = re.sub(r"<tool_call>.*?</tool_call>", "", str(msg.content), flags=re.DOTALL).strip()
            if summary:
                return summary[:max_len]

    for msg in messages:
        if isinstance(msg, ToolMessage) and msg.status == "success":
            evidence_parts.append(f"{msg.name}: {str(msg.content)[:150]}")

    evidence = " | ".join(evidence_parts)
    return evidence[:max_len] if len(evidence) > max_len else evidence


def create_step_record(
    agent_name: str,
    intent: str,
    messages: List,
    original_msg_count: int
) -> StepRecord:
    """
    创建 StepRecord。

    Args:
        agent_name: Agent 名称
        intent: 本步意图描述
        messages: 执行后的完整消息列表
        original_msg_count: 执行前的消息数量

    Returns:
        StepRecord 对象
    """
    # 只处理新增的消息
    new_messages = messages[original_msg_count:] if len(messages) > original_msg_count else messages

    tool_calls, tool_outputs = extract_tool_records(new_messages)
    evidence = extract_evidence(new_messages)

    # Log to step logger
    logger = get_step_logger()
    if logger:
        # Convert to dict format for logging
        tc_dicts = [{"tool_name": tc.tool_name, "args": tc.args} for tc in tool_calls]
        to_dicts = [{"tool_name": to.tool_name, "output": to.output, "status": to.status, "error": to.error}
                    for to in tool_outputs]

        # Extract LLM output from messages
        llm_output = None
        for msg in new_messages:
            if isinstance(msg, AIMessage) and msg.content:
                llm_output = msg.content
                break

        logger.log_worker_step(
            agent_name=agent_name,
            intent=intent,
            tool_calls=tc_dicts,
            tool_outputs=to_dicts,
            evidence=evidence,
            llm_output=llm_output
        )

    return StepRecord(
        agent=agent_name,
        intent=intent,
        tool_calls=tool_calls,
        tool_outputs=tool_outputs,
        evidence=evidence
    )
