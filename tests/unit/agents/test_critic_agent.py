"""tests/unit/agents/test_critic_agent.py"""
import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, AsyncMock

ROOT = Path(__file__).parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.agents.critic_agent import CriticAgent


def _make_critic(score=0.85, passed=True):
    llm = MagicMock()
    resp_content = json.dumps({
        "accuracy": score,
        "completeness": score,
        "source_reliability": score,
        "score": score,
        "passed": passed,
        "reason": "测试回答"
    })
    llm.ainvoke = AsyncMock(return_value=MagicMock(content=resp_content))
    return CriticAgent(llm=llm, score_threshold=0.7, max_retries=3)


def test_critic_passes_good_answer():
    critic = _make_critic(score=0.9)
    result = asyncio.run(critic.evaluate(
        query="净利润是多少",
        answer="平安银行2023年净利润464.55亿元",
        context_chunks=["平安银行2023年净利润464.55亿元，同比增长2.1%"],
        intent="rag",
    ))
    assert result.passed
    assert result.score >= 0.7
    print(f"✓ test_critic_passes_good_answer score={result.score}")


def test_critic_fails_bad_answer():
    critic = _make_critic(score=0.4, passed=False)
    result = asyncio.run(critic.evaluate(
        query="净利润是多少",
        answer="我不知道",
        context_chunks=[],
        intent="rag",
    ))
    assert not result.passed
    assert result.score < 0.7
    print(f"✓ test_critic_fails_bad_answer score={result.score}")


def test_critic_should_retry():
    critic = _make_critic(score=0.4, passed=False)
    result = asyncio.run(critic.evaluate(
        "问题", "差答案", [], "rag", attempt=1
    ))
    assert critic.should_retry(result)
    print("✓ test_critic_should_retry")


def test_critic_no_retry_at_max():
    critic = _make_critic(score=0.4, passed=False)
    result = asyncio.run(critic.evaluate(
        "问题", "差答案", [], "rag", attempt=3
    ))
    assert not critic.should_retry(result)
    print("✓ test_critic_no_retry_at_max")


def test_critic_skip_chat_intent():
    critic = _make_critic()
    assert critic.should_skip("chat")
    assert not critic.should_skip("rag")
    assert not critic.should_skip("calculate")
    print("✓ test_critic_skip_chat_intent")


def test_critic_handles_parse_error():
    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=MagicMock(content="不是json格式"))
    critic = CriticAgent(llm=llm)
    result = asyncio.run(critic.evaluate("问题", "答案", [], "rag"))
    assert result.passed  # 解析失败默认通过
    print("✓ test_critic_handles_parse_error")


def test_critic_weighted_score():
    """验证加权计算：accuracy*0.5 + completeness*0.3 + source*0.2"""
    llm = MagicMock()
    resp = json.dumps({
        "accuracy": 1.0,
        "completeness": 0.5,
        "source_reliability": 0.5,
        "passed": True,
        "reason": "test"
    })
    llm.ainvoke = AsyncMock(return_value=MagicMock(content=resp))
    critic = CriticAgent(llm=llm)
    result = asyncio.run(critic.evaluate("q", "a", [], "rag"))
    expected = 1.0*0.5 + 0.5*0.3 + 0.5*0.2
    assert abs(result.score - expected) < 0.01
    print(f"✓ test_critic_weighted_score expected={expected:.3f} got={result.score}")


if __name__ == "__main__":
    test_critic_passes_good_answer()
    test_critic_fails_bad_answer()
    test_critic_should_retry()
    test_critic_no_retry_at_max()
    test_critic_skip_chat_intent()
    test_critic_handles_parse_error()
    test_critic_weighted_score()
    print("\n全部通过")
