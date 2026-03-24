"""
base.py - 横切：统一数据格式
三个数据源统一转成 AgentContext 注入 Prompt
Agent 不感知数据来源是文档还是实时搜索
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class FinDoc:
    """RAG 知识库的文档 chunk。"""
    content:   str
    source:    str                    # 文件名或路径
    doc_type:  str                    # annual_report / fund_prospectus / regulation / web_content
    page:      int       = 0
    chunk_id:  str       = ""
    metadata:  dict      = field(default_factory=dict)


@dataclass
class EvalItem:
    """FinEval 评估数据集的单条记录。"""
    question:  str
    answer:    str
    options:   list[str] = field(default_factory=list)
    intent:    str       = "rag"     # rag / calc / chat
    category:  str       = ""
    source:    str       = "fineval"


@dataclass
class SearchResult:
    """Tavily 实时搜索结果。"""
    content:   str
    url:       str
    title:     str       = ""
    score:     float     = 0.0
    published: str       = ""
    query:     str       = ""
    cached:    bool      = False      # True 时从 Redis 取，不重复计费


@dataclass
class AgentContext:
    """
    统一注入 Prompt 的上下文结构。
    RAG 检索结果和搜索结果都转成 context_chunks，
    Agent 只看 AgentContext，不感知数据来源。
    """
    question:       str
    context_chunks: list[str]         = field(default_factory=list)
    context_type:   Literal["doc", "search", "none"] = "none"
    sources:        list[str]         = field(default_factory=list)
    chat_history:   list              = field(default_factory=list)
    memory_context: str               = ""

    def to_prompt(self) -> str:
        """把 AgentContext 转成最终注入 LLM 的 Prompt 字符串。"""
        parts = []
        if self.memory_context:
            parts.append(f"【历史记忆】
{self.memory_context}")
        if self.context_chunks:
            ctx = "
---
".join(self.context_chunks)
            label = "知识库" if self.context_type == "doc" else "实时搜索"
            parts.append(f"【参考资料（来源：{label}）】
{ctx}")
        if self.sources:
            parts.append(f"【来源】{' | '.join(self.sources)}")
        parts.append(f"【问题】
{self.question}")
        return "

".join(parts)


def findoc_to_context(docs: list[FinDoc]) -> AgentContext:
    """把 RAG 检索结果转成 AgentContext。"""
    return AgentContext(
        question="",
        context_chunks=[d.content for d in docs],
        context_type="doc",
        sources=[f"{d.source} p{d.page}" for d in docs],
    )


def search_to_context(results: list[SearchResult]) -> AgentContext:
    """把搜索结果转成 AgentContext。"""
    return AgentContext(
        question="",
        context_chunks=[r.content for r in results],
        context_type="search",
        sources=[r.url for r in results],
    )


if __name__ == "__main__":
    # 验证数据格式
    doc = FinDoc(content="基金管理费率1.5%", source="易方达蓝筹.pdf",
                 doc_type="fund_prospectus", page=12)
    ctx = findog_to_context([doc])
    ctx.question = "管理费率是多少？"
    print("✓ FinDoc → AgentContext")
    print(ctx.to_prompt())
