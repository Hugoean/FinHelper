"""
memory_manager.py - 三层记忆管理
短期：内存（最近10条）
中期：MySQL（历史对话，按用户查）
长期：Chroma（语义检索历史）
"""
from __future__ import annotations
import sys
from pathlib import Path
from datetime import datetime
from collections import defaultdict

ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from backend.config.settings import Settings
from backend.config.logger import get_logger

log = get_logger("memory")


class MemoryManager:
    """
    三层记忆管理器。

    短期：内存字典，会话内有效，重启清空
    中期：MySQL，持久化，按 session_id 查
    长期：Chroma，向量化，语义相似检索
    （MySQL 和 Chroma Week 3 接入，现在先用内存模拟）
    """

    def __init__(self, settings: Settings, vectorstore=None):
        self._s   = settings
        self._vs  = vectorstore
        # 短期记忆：{session_id: [BaseMessage, ...]}
        self._short: dict[str, list[BaseMessage]] = defaultdict(list)
        self._max = settings.memory.short_term.get("max_messages", 10)

    # ── 短期记忆 ──────────────────────────────────────────────
    def add_message(self, session_id: str, role: str, content: str):
        """添加一条消息到短期记忆。"""
        msg = HumanMessage(content=content) if role == "user" else AIMessage(content=content)
        history = self._short[session_id]
        history.append(msg)
        # 超出上限时删最旧的（保留最近 max 条）
        if len(history) > self._max:
            self._short[session_id] = history[-self._max:]
        log.debug("添加短期记忆", extra={"session": session_id, "role": role, "len": len(self._short[session_id])})

    def get_history(self, session_id: str) -> list[BaseMessage]:
        """获取当前会话的历史消息。"""
        return self._short.get(session_id, [])

    def clear_session(self, session_id: str):
        """清除某个会话的短期记忆。"""
        self._short.pop(session_id, None)

    # ── 上下文注入 ────────────────────────────────────────────
    def get_context(self, session_id: str, query: str) -> list[BaseMessage]:
        """
        获取注入 Prompt 的完整上下文。
        现在只用短期记忆，Week 3 加入中期+长期。

        Args:
            session_id: 会话ID
            query:      当前问题（未来用于长期语义检索）
        Returns:
            list[BaseMessage] 历史消息列表
        """
        history = self.get_history(session_id)
        log.debug("获取上下文", extra={"session": session_id, "history_len": len(history)})
        return history
