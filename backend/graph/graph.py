"""
graph.py - 第5层：LangGraph 编排
两条独立链路：
  链路一（对话）：supervisor → critic → (重试循环) → END
  链路二（入库）：ingest → END
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import TypedDict

ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langgraph.graph import StateGraph, END
from backend.config.logger import get_logger
from backend.agents.supervisor_agent import SupervisorAgent, SupervisorResult
from backend.agents.critic_agent import CriticAgent, CriticResult
from backend.agents.ingest_agent import IngestAgent, IngestResult

log = get_logger("graph")


# ── 链路一：对话状态 ──────────────────────────────────────────
class ChatState(TypedDict):
    query:          str
    chat_history:   list
    sv_result:      SupervisorResult | None
    critic_result:  CriticResult | None
    attempt:        int
    final_answer:   str
    final_sources:  list[str]


# ── 链路二：入库状态 ──────────────────────────────────────────
class IngestState(TypedDict):
    pdf_paths:  list[str]       # 待入库的文件路径列表
    results:    list[IngestResult]  # 入库结果


# ── 链路一节点 ────────────────────────────────────────────────
def make_supervisor_node(agent: SupervisorAgent):
    async def supervisor_node(state: ChatState) -> dict:
        log.info("supervisor_node", extra={"attempt": state["attempt"]})
        result = await agent.run(state["query"], state.get("chat_history"))
        return {"sv_result": result, "attempt": state["attempt"] + 1}
    return supervisor_node


def make_critic_node(agent: CriticAgent):
    async def critic_node(state: ChatState) -> dict:
        sv = state["sv_result"]
        if agent.should_skip(sv.intent):
            log.info("critic跳过", extra={"intent": sv.intent})
            return {
                "critic_result": CriticResult(
                    score=1.0, passed=True, reason="跳过",
                    accuracy=1.0, completeness=1.0,
                    source_reliability=1.0, attempt=state["attempt"],
                ),
                "final_answer": sv.answer,
                "final_sources": sv.sources,
            }
        result = await agent.evaluate(
            query=state["query"],
            answer=sv.answer,
            context_chunks=sv.context_chunks,
            intent=sv.intent,
            attempt=state["attempt"],
        )
        update = {"critic_result": result}
        if result.passed:
            update["final_answer"] = sv.answer
            update["final_sources"] = sv.sources
        return update
    return critic_node


def should_retry(state: ChatState) -> str:
    critic = state.get("critic_result")
    sv     = state.get("sv_result")
    if critic is None:
        return "end"
    if sv and sv.intent == "chat":
        return "end"
    if critic.passed:
        return "end"
    if state["attempt"] > 3:
        log.warning("超过最大重试次数，强制结束")
        return "end"
    log.info("Critic未通过，重试", extra={"score": critic.score, "attempt": state["attempt"]})
    return "retry"


# ── 链路二节点 ────────────────────────────────────────────────
def make_ingest_node(agent: IngestAgent):
    async def ingest_node(state: IngestState) -> dict:
        log.info("ingest_node", extra={"files": len(state["pdf_paths"])})
        results = await agent.ingest_batch(state["pdf_paths"])
        ok = sum(1 for r in results if r.success)
        log.info("入库完成", extra={"success": ok, "total": len(results)})
        return {"results": results}
    return ingest_node


# ── 构建两条链路 ──────────────────────────────────────────────
def build_chat_graph(supervisor: SupervisorAgent, critic: CriticAgent):
    """
    构建对话链路图。
    supervisor → critic → END（通过）
                       ↗（重试，最多3次）
    """
    g = StateGraph(ChatState)
    g.add_node("supervisor", make_supervisor_node(supervisor))
    g.add_node("critic",     make_critic_node(critic))
    g.set_entry_point("supervisor")
    g.add_edge("supervisor", "critic")
    g.add_conditional_edges(
        "critic",
        should_retry,
        {"end": END, "retry": "supervisor"},
    )
    return g.compile()


def build_ingest_graph(ingest: IngestAgent):
    """
    构建入库链路图。
    ingest → END
    独立运行，不与对话链路共享状态。
    """
    g = StateGraph(IngestState)
    g.add_node("ingest", make_ingest_node(ingest))
    g.set_entry_point("ingest")
    g.add_edge("ingest", END)
    return g.compile()


# ── 对外接口 ──────────────────────────────────────────────────
async def run_chat(query: str, chat_graph, chat_history: list | None = None) -> dict:
    """
    用户提问入口。
    Args:
        query:        用户问题
        chat_graph:   build_chat_graph 返回的图
        chat_history: 历史消息
    Returns:
        {"answer": str, "sources": list, "intent": str, "attempts": int}
    """
    state: ChatState = {
        "query":         query,
        "chat_history":  chat_history or [],
        "sv_result":     None,
        "critic_result": None,
        "attempt":       1,
        "final_answer":  "",
        "final_sources": [],
    }
    final = await chat_graph.ainvoke(state)
    answer = final.get("final_answer") or (
        final["sv_result"].answer if final.get("sv_result") else "抱歉，无法回答。"
    )
    return {
        "answer":   answer,
        "sources":  final.get("final_sources", []),
        "intent":   final["sv_result"].intent if final.get("sv_result") else "unknown",
        "attempts": final["attempt"] - 1,
    }


async def run_ingest(pdf_paths: list[str], ingest_graph) -> list[IngestResult]:
    """
    文件入库入口。
    Args:
        pdf_paths:    待入库的 PDF 路径列表
        ingest_graph: build_ingest_graph 返回的图
    Returns:
        list[IngestResult]
    """
    state: IngestState = {
        "pdf_paths": pdf_paths,
        "results":   [],
    }
    final = await ingest_graph.ainvoke(state)
    return final.get("results", [])
