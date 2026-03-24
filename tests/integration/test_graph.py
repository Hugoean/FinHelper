"""tests/integration/test_graph.py"""
import asyncio
import sys
from pathlib import Path
from unittest.mock import MagicMock, AsyncMock

ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.agents.supervisor_agent import SupervisorResult
from backend.agents.critic_agent import CriticResult
from backend.agents.ingest_agent import IngestResult
from backend.graph.graph import build_chat_graph, build_ingest_graph, run_chat, run_ingest


def _sv(intent="rag", answer="测试答案"):
    sv = MagicMock()
    sv.run = AsyncMock(return_value=SupervisorResult(
        intent=intent, answer=answer,
        sources=["知识库"], tool_used=intent, context_chunks=["chunk1"]
    ))
    return sv


def _cr(passed=True, score=0.85):
    cr = MagicMock()
    cr.should_skip.return_value = False
    cr.evaluate = AsyncMock(return_value=CriticResult(
        score=score, passed=passed, reason="测试",
        accuracy=score, completeness=score,
        source_reliability=score, attempt=1,
    ))
    return cr


# ── 对话链路测试 ──────────────────────────────────────────────
def test_chat_passes_first_try():
    graph = build_chat_graph(_sv(answer="净利润464亿"), _cr(passed=True))
    result = asyncio.run(run_chat("净利润多少", graph))
    assert result["answer"] == "净利润464亿"
    assert result["attempts"] == 1
    print(f"✓ test_chat_passes_first_try")


def test_chat_retries_then_passes():
    sv = _sv(answer="答案")
    cr = MagicMock()
    cr.should_skip.return_value = False
    cr.evaluate = AsyncMock(side_effect=[
        CriticResult(score=0.5, passed=False, reason="不行",
                     accuracy=0.5, completeness=0.5, source_reliability=0.5, attempt=1),
        CriticResult(score=0.9, passed=True, reason="通过",
                     accuracy=0.9, completeness=0.9, source_reliability=0.9, attempt=2),
    ])
    graph = build_chat_graph(sv, cr)
    result = asyncio.run(run_chat("问题", graph))
    assert result["attempts"] == 2
    print(f"✓ test_chat_retries_then_passes attempts={result['attempts']}")


def test_chat_skips_critic_for_chat():
    sv = _sv(intent="chat", answer="你好！")
    cr = MagicMock()
    cr.should_skip.return_value = True
    graph = build_chat_graph(sv, cr)
    result = asyncio.run(run_chat("你好", graph))
    assert result["intent"] == "chat"
    print("✓ test_chat_skips_critic_for_chat")


def test_chat_force_ends_after_max():
    sv = _sv(answer="答案")
    cr = MagicMock()
    cr.should_skip.return_value = False
    cr.evaluate = AsyncMock(return_value=CriticResult(
        score=0.4, passed=False, reason="一直不行",
        accuracy=0.4, completeness=0.4, source_reliability=0.4, attempt=1,
    ))
    graph = build_chat_graph(sv, cr)
    result = asyncio.run(run_chat("问题", graph))
    assert result["attempts"] <= 4
    print(f"✓ test_chat_force_ends_after_max attempts={result['attempts']}")


# ── 入库链路测试 ──────────────────────────────────────────────
def test_ingest_graph_runs():
    ingest = MagicMock()
    ingest.ingest_batch = AsyncMock(return_value=[
        IngestResult(doc_type="annual_report", chunks_written=5,
                     source="test.pdf", success=True),
    ])
    graph = build_ingest_graph(ingest)
    results = asyncio.run(run_ingest(["test.pdf"], graph))
    assert len(results) == 1
    assert results[0].success
    assert results[0].chunks_written == 5
    print("✓ test_ingest_graph_runs")


def test_ingest_graph_independent_from_chat():
    """入库链路和对话链路状态完全独立"""
    ingest = MagicMock()
    ingest.ingest_batch = AsyncMock(return_value=[
        IngestResult(doc_type="regulation", chunks_written=3,
                     source="law.pdf", success=True),
    ])
    ingest_graph = build_ingest_graph(ingest)
    chat_graph = build_chat_graph(_sv(), _cr())

    # 两个图同时跑，互不影响
    async def run_both():
        r1 = await run_chat("问题", chat_graph)
        r2 = await run_ingest(["law.pdf"], ingest_graph)
        return r1, r2

    r1, r2 = asyncio.run(run_both())
    assert r1["answer"] == "测试答案"
    assert r2[0].doc_type == "regulation"
    print("✓ test_ingest_graph_independent_from_chat")


if __name__ == "__main__":
    test_chat_passes_first_try()
    test_chat_retries_then_passes()
    test_chat_skips_critic_for_chat()
    test_chat_force_ends_after_max()
    test_ingest_graph_runs()
    test_ingest_graph_independent_from_chat()
    print("\n全部通过")
