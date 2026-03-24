"""
chat_tool.py - 第3层：兜底对话 Tool
直接调 LLM，无 RAG，无搜索
用于闲聊、意图不明确时的降级处理
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from backend.config.logger import get_logger, timer

log = get_logger("chat_tool")

SYSTEM_PROMPT = """你是 FinHelper，一个专业的金融知识助手。
你擅长解答金融、投资、理财、银行、保险等相关问题。
对于不确定的信息，你会明确告知用户，不会捏造数据。
回答要简洁专业，必要时举例说明。"""


async def chat_tool(
    query: str,
    llm: ChatOpenAI,
    chat_history: list | None = None,
) -> str:
    """
    兜底对话 Tool（异步版）。

    Args:
        query:        用户问题
        llm:          ChatOpenAI 实例（依赖注入）
        chat_history: 历史消息列表（可选）
    Returns:
        LLM 回复字符串
    """
    log.info("chat_tool 调用", extra={"query": query[:60]})

    messages = [SystemMessage(content=SYSTEM_PROMPT)]

    if chat_history:
        messages.extend(chat_history[-6:])  # 只保留最近3轮

    messages.append(HumanMessage(content=query))

    with timer("LLM推理", log):
        response = await llm.ainvoke(messages)

    content = response.content
    log.info("chat_tool 完成", extra={"length": len(content)})
    return content
