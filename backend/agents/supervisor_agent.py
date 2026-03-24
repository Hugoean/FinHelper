"""
supervisor_agent.py - 第4层：Supervisor Agent
职责：意图识别 → 选择并调用对应 Tool → 返回结果
ReAct 模式：Reasoning + Acting，自主决定调哪个 Tool
"""
from __future__ import annotations
import asyncio
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Literal

ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.vectorstores import Chroma

from backend.config.settings import Settings
from backend.config.logger import get_logger, AgentTracer, timer
from backend.tools.rag_tool import rag_tool
from backend.tools.calculate_tool import calculate_tool
from backend.tools.search_tool import search_tool, format_search_results
from backend.tools.chat_tool import chat_tool

log = get_logger("supervisor")

Intent = Literal["rag", "calculate", "search", "chat"]


@dataclass
class SupervisorResult:
    intent: Intent
    answer: str
    sources: list[str]
    tool_used: str
    context_chunks: list[str]


INTENT_PROMPT = """你是一个金融问答系统的意图识别器。
根据用户问题，判断应该使用哪个工具：

- rag：需要查询金融文档知识库（年报、基金说明书、监管文件等）
- calculate：需要数值计算（贷款月供、复利、年化收益率等）
- search：需要实时信息（最新行情、近期新闻、当前政策等）
- chat：闲聊或无法归类的问题

只返回一个词：rag / calculate / search / chat
不要输出任何其他内容。"""


class SupervisorAgent:
    """
    Supervisor Agent：意图识别 + Tool 调用。

    设计原则：
    - 所有依赖通过构造函数注入，不读全局 settings
    - 方便测试时传入 mock 对象
    - 每次调用完整记录到 AgentTracer
    """

    def __init__(
        self,
        llm_supervisor: ChatOpenAI,
        llm_chat: ChatOpenAI,
        vectorstore: Chroma,
        settings: Settings,
        tavily_client=None,
        redis_client=None,
    ):
        self._llm_sv   = llm_supervisor
        self._llm_chat = llm_chat
        self._vs       = vectorstore
        self._s        = settings
        self._tavily   = tavily_client
        self._redis    = redis_client
        self._tracer   = AgentTracer("supervisor")

    async def _identify_intent(self, query: str) -> Intent:
        """用 LLM 判断意图，失败时降级为 chat。"""
        try:
            messages = [
                SystemMessage(content=INTENT_PROMPT),
                HumanMessage(content=query),
            ]
            resp = await self._llm_sv.ainvoke(messages)
            intent = resp.content.strip().lower()
            if intent not in ("rag", "calculate", "search", "chat"):
                log.warning(f"意图识别结果异常: {intent!r}，降级为 chat")
                return "chat"
            return intent
        except Exception as e:
            log.error(f"意图识别失败: {e}，降级为 chat")
            return "chat"

    async def run(self, query: str, chat_history: list | None = None) -> SupervisorResult:
        """
        处理用户问题的主入口。

        Args:
            query:        用户问题
            chat_history: 历史消息（可选）
        Returns:
            SupervisorResult
        """
        self._tracer.start(query)

        # 1. 意图识别
        with timer("意图识别", log):
            intent = await self._identify_intent(query)
        self._tracer.tool_call("intent", {"intent": intent})
        log.info("意图识别完成", extra={"intent": intent})

        # 2. 按意图调用 Tool
        answer = ""
        sources = []
        context_chunks = []

        if intent == "rag":
            rag_cfg = self._s.rag.get_doc_config("default")
            self._tracer.tool_call("rag_tool", {"query": query[:60]})
            chunks = await rag_tool(query, "default", rag_cfg, self._vs)
            context_chunks = chunks
            sources = ["知识库"]

            # 用检索到的 chunk 生成答案
            context = "\n---\n".join(chunks) if chunks else "未找到相关文档。"
            prompt = f"根据以下参考资料回答问题，如果资料不足请说明。\n\n【参考资料】\n{context}\n\n【问题】\n{query}"
            answer = await chat_tool(prompt, self._llm_chat, chat_history)
            self._tracer.tool_result("rag_tool", {"chunks": len(chunks)})

        elif intent == "calculate":
            # LLM 从问题中提取计算参数
            self._tracer.tool_call("calculate_tool", {"query": query[:60]})
            extract_prompt = f"""从用户问题中提取金融计算参数，返回 JSON。
问题：{query}

如果是贷款计算，返回：{{"intent":"loan","params":{{"principal":数字,"annual_rate":小数,"years":数字}}}}
如果是复利计算，返回：{{"intent":"compound","params":{{"principal":数字,"annual_rate":小数,"years":数字}}}}
如果是年化收益率，返回：{{"intent":"annual_return","params":{{"principal":数字,"final_amount":数字,"years":数字}}}}
只返回JSON，不要其他内容。"""
            import json
            resp = await self._llm_sv.ainvoke([HumanMessage(content=extract_prompt)])
            try:
                parsed = json.loads(resp.content.strip())
                result = calculate_tool(parsed["intent"], parsed["params"])
                answer = result["summary"]
                sources = ["计算结果"]
            except Exception as e:
                log.error(f"计算参数解析失败: {e}")
                answer = await chat_tool(query, self._llm_chat, chat_history)
            self._tracer.tool_result("calculate_tool", {"answer": answer[:60]})

        elif intent == "search":
            if self._tavily is None:
                log.warning("Tavily 未配置，降级为 chat")
                answer = await chat_tool(query, self._llm_chat, chat_history)
            else:
                self._tracer.tool_call("search_tool", {"query": query[:60]})
                search_cfg = self._s.search
                results = await search_tool(
                    query, self._tavily,
                    max_results=search_cfg.max_results,
                    search_depth=search_cfg.search_depth,
                    redis_client=self._redis,
                    cache_ttl=search_cfg.cache_ttl_seconds,
                )
                context = format_search_results(results)
                sources = [r["url"] for r in results]
                prompt = f"根据以下实时搜索结果回答问题。\n\n{context}\n\n问题：{query}"
                answer = await chat_tool(prompt, self._llm_chat, chat_history)
                self._tracer.tool_result("search_tool", {"results": len(results)})

        else:  # chat
            self._tracer.tool_call("chat_tool", {"query": query[:60]})
            answer = await chat_tool(query, self._llm_chat, chat_history)
            self._tracer.tool_result("chat_tool", {"length": len(answer)})

        self._tracer.end(answer[:80])

        return SupervisorResult(
            intent=intent,
            answer=answer,
            sources=sources,
            tool_used=intent,
            context_chunks=context_chunks,
        )
