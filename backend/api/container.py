"""
container.py - 依赖容器
所有服务的初始化都在这里，其他文件从这里取依赖。
换模型/换配置只改这一个文件。
"""
from __future__ import annotations
from pathlib import Path
import sys

ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config.settings import get_settings
from backend.config.logger import get_logger
from backend.models.model_router import get_llm
from backend.agents.supervisor_agent import SupervisorAgent
from backend.agents.critic_agent import CriticAgent
from backend.agents.ingest_agent import IngestAgent
from backend.tools.rag_tool import build_vectorstore
from backend.graph.graph import build_chat_graph, build_ingest_graph
from backend.memory.memory_manager import MemoryManager

log = get_logger("container")

# 全局状态，启动时初始化一次
_state: dict = {}


def get_state() -> dict:
    return _state


def init():
    """启动时调用一次，初始化所有依赖。"""
    log.info("初始化依赖...")
    s  = get_settings()
    vs = build_vectorstore(
        persist_dir=str(ROOT / s.chroma.persist_directory),
        collection_name=s.chroma.collection_docs,
    )
    supervisor = SupervisorAgent(
        llm_supervisor=get_llm("supervisor"),
        llm_chat=get_llm("chat"),
        vectorstore=vs,
        settings=s,
    )
    critic = CriticAgent(
        llm=get_llm("critic"),
        score_threshold=s.critic.score_threshold,
        max_retries=s.critic.max_retries,
        score_weights=s.critic.score_weights,
    )
    ingest = IngestAgent(llm=get_llm("ingest"), vectorstore=vs, settings=s)

    _state.update({
        "settings":     s,
        "vectorstore":  vs,
        "chat_graph":   build_chat_graph(supervisor, critic),
        "ingest_graph": build_ingest_graph(ingest),
        "memory":       MemoryManager(s, vs),
    })
    log.info("依赖初始化完成")


def teardown():
    _state.clear()
