"""tests/unit/tools/test_search_chat_tool.py"""
import asyncio
import sys
from pathlib import Path
from unittest.mock import MagicMock, AsyncMock, patch

ROOT = Path(__file__).parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ── search_tool 测试 ──────────────────────────────────────────
def test_search_returns_results():
    from backend.tools.search_tool import search_tool

    tavily = MagicMock()
    tavily.search.return_value = {
        "results": [
            {"title": "新闻1", "url": "http://a.com", "content": "内容1", "score": 0.9},
            {"title": "新闻2", "url": "http://b.com", "content": "内容2", "score": 0.8},
        ]
    }
    results = asyncio.run(search_tool("沪深300最新行情", tavily))
    assert len(results) == 2
    assert results[0]["title"] == "新闻1"
    print("✓ test_search_returns_results")


def test_search_uses_cache():
    from backend.tools.search_tool import search_tool

    tavily = MagicMock()
    cached_data = [{"title": "缓存结果", "url": "http://c.com", "content": "缓存内容", "score": 0.7}]

    redis = MagicMock()
    redis.get = AsyncMock(return_value='[{"title":"缓存结果","url":"http://c.com","content":"缓存内容","score":0.7}]')

    results = asyncio.run(search_tool("测试query", tavily, redis_client=redis))
    assert results[0]["title"] == "缓存结果"
    tavily.search.assert_not_called()  # 有缓存不调API
    print("✓ test_search_uses_cache")


def test_search_writes_cache():
    from backend.tools.search_tool import search_tool

    tavily = MagicMock()
    tavily.search.return_value = {"results": [
        {"title": "t", "url": "u", "content": "c", "score": 0.5}
    ]}

    redis = MagicMock()
    redis.get = AsyncMock(return_value=None)
    redis.setex = AsyncMock()

    asyncio.run(search_tool("新查询", tavily, redis_client=redis, cache_ttl=3600))
    redis.setex.assert_called_once()
    print("✓ test_search_writes_cache")


def test_format_search_results():
    from backend.tools.search_tool import format_search_results
    results = [{"title": "标题", "url": "http://x.com", "content": "正文内容"}]
    text = format_search_results(results)
    assert "标题" in text and "http://x.com" in text
    print("✓ test_format_search_results")


# ── chat_tool 测试 ────────────────────────────────────────────
def test_chat_tool_returns_string():
    from backend.tools.chat_tool import chat_tool

    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=MagicMock(content="我是FinHelper"))

    result = asyncio.run(chat_tool("你好", llm))
    assert result == "我是FinHelper"
    print("✓ test_chat_tool_returns_string")


def test_chat_tool_with_history():
    from backend.tools.chat_tool import chat_tool
    from langchain_core.messages import HumanMessage, AIMessage

    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=MagicMock(content="收益率约5%"))

    history = [
        HumanMessage(content="我有10万想投资"),
        AIMessage(content="可以考虑基金定投"),
    ]
    result = asyncio.run(chat_tool("收益率大概多少", llm, chat_history=history))
    assert "收益率" in result
    print("✓ test_chat_tool_with_history")


if __name__ == "__main__":
    test_search_returns_results()
    test_search_uses_cache()
    test_search_writes_cache()
    test_format_search_results()
    test_chat_tool_returns_string()
    test_chat_tool_with_history()
    print("\n全部通过")
