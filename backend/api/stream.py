"""
stream.py - 流式生成逻辑
只改这个文件来调整流式行为、意图处理、Prompt等。
"""
from __future__ import annotations
import asyncio
import json
from typing import AsyncGenerator

from langchain_core.messages import HumanMessage, SystemMessage

from backend.config.logger import get_logger
from backend.models.model_router import get_llm
from backend.agents.supervisor_agent import INTENT_PROMPT
from backend.tools.rag_tool import rag_tool
from backend.tools.search_tool import search_tool, format_search_results
from backend.tools.calculate_tool import calculate_tool
from backend.api.container import get_state

log = get_logger("stream")

SYSTEM_PROMPT = "你是 FinHelper，专业金融助手。回答准确简洁，引用来源数据。"


async def chat_stream(query: str, session_id: str) -> AsyncGenerator[str, None]:
    """
    完整的流式对话生成器。
    意图 → 检索/搜索/计算 → LLM流式生成 → SSE推送
    """
    state = get_state()
    s     = state["settings"]
    vs    = state["vectorstore"]
    mem   = state["memory"]
    llm   = get_llm("chat")

    try:
        history = mem.get_context(session_id, query)

        # 1. 意图识别
        intent = await _detect_intent(query)

        context_str, sources = "", []

        # 2. 按意图获取上下文
        if intent == "calculate":
            async for event in _handle_calculate(query, intent, mem, session_id):
                yield event
            return

        elif intent == "search":
            context_str, sources = await _handle_search(query, s)

        elif intent == "rag":
            context_str, sources = await _handle_rag(query, s, vs)

        # 3. 构建消息列表
        messages = _build_messages(query, history, context_str)

        # 4. 流式生成
        full = ""
        async for chunk in llm.astream(messages):
            token = chunk.content
            if token:
                full += token
                yield f'data: {json.dumps({"token": token, "done": False}, ensure_ascii=False)}\n\n'

        # 5. 结束帧
        yield f'data: {json.dumps({"done": True, "intent": intent, "sources": sources, "attempts": 1})}\n\n'

        # 6. 存入记忆
        mem.add_message(session_id, "user", query)
        mem.add_message(session_id, "assistant", full)

    except Exception as e:
        log.error(f"流式生成失败: {e}", exc_info=True)
        yield f'data: {json.dumps({"error": str(e), "done": True})}\n\n'


async def _detect_intent(query: str) -> str:
    resp = await get_llm("supervisor").ainvoke([
        SystemMessage(content=INTENT_PROMPT),
        HumanMessage(content=query),
    ])
    intent = resp.content.strip().lower()
    return intent if intent in ("rag", "calculate", "search", "chat") else "chat"


async def _handle_rag(query, s, vs):
    rag_cfg = s.rag.get_doc_config("default")
    chunks  = await rag_tool(query, "default", rag_cfg, vs)
    if chunks:
        return "\n---\n".join(chunks[:3]), ["知识库"]
    return "", []


async def _handle_search(query, s):
    try:
        results = await search_tool(query, s.search, None)
        if results:
            return format_search_results(results), [r.get("url","") for r in results[:3]]
    except Exception as e:
        log.warning(f"搜索失败，降级chat: {e}")
    return "", []


async def _handle_calculate(query, intent, mem, session_id):
    """计算意图：直接流式返回计算结果。"""
    try:
        extract = await get_llm("supervisor").ainvoke([
            HumanMessage(content=f"提取计算参数返回JSON：{query}")
        ])
        parsed = json.loads(extract.content.strip())
        result = calculate_tool(parsed["intent"], parsed["params"])
        for char in result["summary"]:
            yield f'data: {json.dumps({"token": char, "done": False}, ensure_ascii=False)}\n\n'
            await asyncio.sleep(0.005)
        yield f'data: {json.dumps({"done": True, "intent": intent, "sources": [], "attempts": 1})}\n\n'
        mem.add_message(session_id, "user", query)
        mem.add_message(session_id, "assistant", result["summary"])
    except Exception as e:
        log.warning(f"计算失败，降级: {e}")
        yield f'data: {json.dumps({"error": str(e), "done": True})}\n\n'


def _build_messages(query, history, context_str):
    messages = [SystemMessage(content=SYSTEM_PROMPT)]
    messages.extend(history[-6:])
    if context_str:
        messages.append(HumanMessage(content=f"参考资料：\n{context_str}\n\n问题：{query}"))
    else:
        messages.append(HumanMessage(content=query))
    return messages
