"""tests/unit/agents/test_supervisor_agent.py"""
import asyncio
import sys
from pathlib import Path
from unittest.mock import MagicMock, AsyncMock

ROOT = Path(__file__).parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _make_agent(intent_response="rag"):
    """构造 mock SupervisorAgent，不需要真实 API。"""
    from backend.agents.supervisor_agent import SupervisorAgent

    llm_sv   = MagicMock()
    llm_chat = MagicMock()
    llm_sv.ainvoke   = AsyncMock(return_value=MagicMock(content=intent_response))
    llm_chat.ainvoke = AsyncMock(return_value=MagicMock(content="这是测试回答"))

    vs = MagicMock()
    vs.asimilarity_search = AsyncMock(return_value=[
        MagicMock(page_content="chunk1"), MagicMock(page_content="chunk2")
    ])

    settings = MagicMock()
    settings.rag.get_doc_config.return_value = MagicMock(top_k=4)
    settings.search.max_results = 5
    settings.search.search_depth = "basic"
    settings.search.cache_ttl_seconds = 3600

    return SupervisorAgent(
        llm_supervisor=llm_sv,
        llm_chat=llm_chat,
        vectorstore=vs,
        settings=settings,
    )


def test_supervisor_rag_intent():
    agent = _make_agent(intent_response="rag")
    result = asyncio.run(agent.run("平安银行的净利润是多少"))
    assert result.intent == "rag"
    assert result.answer == "这是测试回答"
    assert len(result.context_chunks) == 2
    print("✓ test_supervisor_rag_intent")


def test_supervisor_chat_intent():
    agent = _make_agent(intent_response="chat")
    result = asyncio.run(agent.run("你好"))
    assert result.intent == "chat"
    assert result.tool_used == "chat"
    print("✓ test_supervisor_chat_intent")


def test_supervisor_invalid_intent_falls_back_to_chat():
    agent = _make_agent(intent_response="invalid_xyz")
    result = asyncio.run(agent.run("随便问点什么"))
    assert result.intent == "chat"
    print("✓ test_supervisor_invalid_intent_falls_back_to_chat")


def test_supervisor_search_without_tavily_falls_back():
    agent = _make_agent(intent_response="search")
    # 没有配置 tavily_client，应该降级为 chat
    result = asyncio.run(agent.run("今天股市怎么样"))
    assert result.answer == "这是测试回答"
    print("✓ test_supervisor_search_without_tavily_falls_back")


if __name__ == "__main__":
    test_supervisor_rag_intent()
    test_supervisor_chat_intent()
    test_supervisor_invalid_intent_falls_back_to_chat()
    test_supervisor_search_without_tavily_falls_back()
    print("\n全部通过")
