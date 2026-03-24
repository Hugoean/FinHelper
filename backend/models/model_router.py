"""
model_router.py - 第2层：多模型动态路由（异步版）
- get_llm() 返回支持 ainvoke 的 ChatOpenAI 实例
- 依赖注入 settings，方便测试时传 mock
"""
from __future__ import annotations
import sys
from pathlib import Path
from functools import lru_cache

ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_openai import ChatOpenAI
from backend.config.settings import get_settings
from backend.config.logger import get_logger

log = get_logger("router")
TASK_TYPES = {"supervisor", "rag", "calculate", "chat", "search", "critic", "ingest"}


class ModelRouter:
    """
    按任务类型动态返回 LLM 实例。
    ChatOpenAI 同时支持同步 invoke 和异步 ainvoke，无需单独维护两个版本。

    用法：
        router = ModelRouter()
        llm = router.get_llm("rag")

        # 同步
        resp = llm.invoke("你好")

        # 异步（推荐）
        resp = await llm.ainvoke("你好")
    """
    def __init__(self, settings=None):
        self._s = settings or get_settings()
        log.info("ModelRouter init",
                 extra={"default": self._s.models.default.model_name,
                        "critic":  self._s.models.critic.model_name})

    def get_llm(self, task: str, temperature: float | None = None) -> ChatOpenAI:
        """
        返回 ChatOpenAI 实例。
        支持 .invoke() 和 .ainvoke()，调用方自己决定用同步还是异步。
        """
        if task not in TASK_TYPES:
            raise ValueError(f"未知任务: {task!r}，支持: {sorted(TASK_TYPES)}")

        entry     = self._s.models.task_model_map[task]
        model_cfg = getattr(self._s.models, entry.model)
        temp      = temperature if temperature is not None else entry.temperature

        log.debug("get_llm", extra={"task": task,
                                    "model": model_cfg.model_name,
                                    "temp": temp})
        return ChatOpenAI(
            model=model_cfg.model_name,
            api_key=self._s.deepseek_api_key,
            base_url=model_cfg.base_url,
            temperature=temp,
            max_tokens=model_cfg.max_tokens,
            timeout=model_cfg.timeout,
            streaming=True,   # 支持 SSE 流式输出
        )

    @property
    def available_tasks(self) -> set:
        return TASK_TYPES.copy()


@lru_cache(maxsize=1)
def get_router() -> ModelRouter:
    return ModelRouter()


def get_llm(task: str, temperature: float | None = None) -> ChatOpenAI:
    """快捷函数，等价于 get_router().get_llm(task)。"""
    return get_router().get_llm(task, temperature)
