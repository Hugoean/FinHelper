"""
critic_agent.py - 第4层：Critic Agent
职责：评估答案质量，决定是否触发重试
使用 DeepSeek R1（推理模型），比生成模型更适合做评分
"""
from __future__ import annotations
import json
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from backend.config.logger import get_logger, timer

log = get_logger("critic")

CRITIC_PROMPT = """你是一个金融问答质量评估专家。
请对以下问答进行评分，返回 JSON 格式结果。

评分维度（每项0-1分）：
- accuracy: 答案是否准确，有无明显错误或幻觉
- completeness: 回答是否完整，是否覆盖了问题的核心要点
- source_reliability: 来源是否可靠（知识库文档 > 实时搜索 > 纯推理）

只返回 JSON，不要其他内容：
{
  "accuracy": 0.0-1.0,
  "completeness": 0.0-1.0,
  "source_reliability": 0.0-1.0,
  "score": 0.0-1.0,
  "passed": true/false,
  "reason": "简短说明"
}"""


@dataclass
class CriticResult:
    score: float
    passed: bool
    reason: str
    accuracy: float
    completeness: float
    source_reliability: float
    attempt: int


class CriticAgent:
    """
    Critic Agent：评估答案质量，决定是否触发重试。

    设计要点：
    - 用 DeepSeek R1（推理模型），推理能力更强，自评偏差更小
    - 权重：accuracy 0.5 / completeness 0.3 / source_reliability 0.2
    - 最多重试 max_retries 次，超出直接返回当前最好结果
    - chat/search 意图跳过 Critic（质量标准不同）
    """

    SKIP_INTENTS = {"chat"}   # 这些意图不需要 Critic 评估

    def __init__(
        self,
        llm: ChatOpenAI,
        score_threshold: float = 0.7,
        max_retries: int = 3,
        score_weights: dict | None = None,
    ):
        self._llm = llm
        self._threshold = score_threshold
        self._max_retries = max_retries
        self._weights = score_weights or {
            "accuracy": 0.5,
            "completeness": 0.3,
            "source_reliability": 0.2,
        }

    def should_skip(self, intent: str) -> bool:
        """chat 等意图跳过 Critic。"""
        return intent in self.SKIP_INTENTS

    async def evaluate(
        self,
        query: str,
        answer: str,
        context_chunks: list[str],
        intent: str,
        attempt: int = 1,
    ) -> CriticResult:
        """
        评估一次回答的质量。

        Args:
            query:          用户问题
            answer:         待评估的答案
            context_chunks: RAG 检索到的 chunks（用于判断是否忠实于来源）
            intent:         意图类型（影响 source_reliability 评分）
            attempt:        当前是第几次尝试
        Returns:
            CriticResult
        """
        log.info("开始评估", extra={"attempt": attempt, "intent": intent})

        context_str = "\n---\n".join(context_chunks[:3]) if context_chunks else "无参考资料（纯推理）"

        user_msg = f"""【问题】{query}

【参考资料】
{context_str}

【待评估答案】
{answer}

请按照评分标准评分。"""

        with timer("Critic评分", log):
            try:
                resp = await self._llm.ainvoke([
                    SystemMessage(content=CRITIC_PROMPT),
                    HumanMessage(content=user_msg),
                ])
                raw = resp.content.strip()
                # 去掉可能的 markdown 代码块
                if raw.startswith("```"):
                    raw = raw.split("```")[1]
                    if raw.startswith("json"):
                        raw = raw[4:]
                parsed = json.loads(raw)
            except Exception as e:
                log.warning(f"Critic 解析失败: {e}，使用默认通过")
                return CriticResult(
                    score=0.75, passed=True,
                    reason="解析失败，默认通过",
                    accuracy=0.75, completeness=0.75,
                    source_reliability=0.75, attempt=attempt,
                )

        # 加权计算总分
        score = (
            parsed.get("accuracy", 0.7) * self._weights["accuracy"] +
            parsed.get("completeness", 0.7) * self._weights["completeness"] +
            parsed.get("source_reliability", 0.7) * self._weights["source_reliability"]
        )
        passed = score >= self._threshold

        result = CriticResult(
            score=round(score, 3),
            passed=passed,
            reason=parsed.get("reason", ""),
            accuracy=parsed.get("accuracy", 0.7),
            completeness=parsed.get("completeness", 0.7),
            source_reliability=parsed.get("source_reliability", 0.7),
            attempt=attempt,
        )

        log.info("评估完成", extra={
            "score": result.score,
            "passed": result.passed,
            "attempt": attempt,
            "reason": result.reason[:60],
        })
        return result

    def should_retry(self, result: CriticResult) -> bool:
        """是否触发重试。"""
        return not result.passed and result.attempt < self._max_retries
