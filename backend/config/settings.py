"""
settings.py - 第1层：配置加载器
支持分文件 config，通过 !include 合并
提供 raw 属性供需要原始 dict 的场景使用
"""
from __future__ import annotations
import os
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any
import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()
ROOT_DIR = Path(__file__).parent.parent.parent
CONFIG_DIR = ROOT_DIR / "config"


# ── yaml !include 支持 ────────────────────────────────────────
class _IncludeLoader(yaml.SafeLoader):
    pass

def _include_constructor(loader, node):
    """支持 !include 语法加载子配置文件。"""
    include_path = Path(loader.name).parent / loader.construct_scalar(node)
    with open(include_path, encoding="utf-8") as f:
        return yaml.load(f, Loader=_IncludeLoader)

_IncludeLoader.add_constructor("!include", _include_constructor)


# ── Pydantic 模型 ─────────────────────────────────────────────
class ModelConfig(BaseModel):
    provider: str
    model_name: str
    base_url: str
    max_tokens: int = 2048
    timeout: int = 30

class TaskModelEntry(BaseModel):
    model: str
    temperature: float

class ModelsConfig(BaseModel):
    default: ModelConfig
    critic: ModelConfig
    task_model_map: dict[str, TaskModelEntry]

class RAGDocTypeConfig(BaseModel):
    chunk_size: int
    overlap: int
    top_k: int
    rerank_top_n: int
    splitter: str = "recursive"

class RAGConfig(BaseModel):
    annual_report: RAGDocTypeConfig
    fund_prospectus: RAGDocTypeConfig
    regulation: RAGDocTypeConfig
    web_content: RAGDocTypeConfig
    default: RAGDocTypeConfig
    rerank_model: str
    rerank_threshold: float = 0.3

    def get_doc_config(self, doc_type: str) -> RAGDocTypeConfig:
        return getattr(self, doc_type, self.default)

class KnowledgeBaseConfig(BaseModel):
    version: str = "auto"
    doc_expiry_years: int = 3
    similarity_threshold: float = 0.95
    min_chunk_length: int = 50
    incremental_update: bool = True

    @property
    def effective_version(self) -> str:
        return date.today().isoformat() if self.version == "auto" else self.version

class ChromaConfig(BaseModel):
    persist_directory: str
    collection_docs: str
    collection_memory: str
    embedding_model: str
    embedding_dimension: int = 1536

class MemoryConfig(BaseModel):
    short_term: dict
    mid_term: dict
    long_term: dict

class CriticConfig(BaseModel):
    score_threshold: float = 0.7
    max_retries: int = 3
    score_weights: dict = Field(
        default={"accuracy": 0.5, "completeness": 0.3, "source_reliability": 0.2}
    )

class SearchConfig(BaseModel):
    provider: str = "tavily"
    max_results: int = 5
    cache_ttl_seconds: int = 3600
    search_depth: str = "basic"

class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = True
    log_level: str = "info"

class TuningConfig(BaseModel):
    n_trials: int = 30
    eval_sample_size: int = 100
    p99_latency_limit: float = 3.0
    output_path: str = "./config/rag.yaml"

class Settings(BaseModel):
    models: ModelsConfig
    rag: RAGConfig
    knowledge_base: KnowledgeBaseConfig
    chroma: ChromaConfig
    memory: MemoryConfig
    critic: CriticConfig
    search: SearchConfig
    server: ServerConfig
    tuning: TuningConfig

    # raw dict，供需要动态访问的场景使用
    model_config = {"arbitrary_types_allowed": True}
    _raw: dict = {}

    def set_raw(self, raw: dict):
        object.__setattr__(self, "_raw", raw)

    @property
    def raw(self) -> dict:
        return self._raw

    # 敏感配置从环境变量读
    @property
    def deepseek_api_key(self) -> str:
        k = os.getenv("DEEPSEEK_API_KEY", "")
        if not k:
            raise EnvironmentError("DEEPSEEK_API_KEY 未设置")
        return k

    @property
    def openai_api_key(self) -> str:
        return os.getenv("OPENAI_API_KEY", "")

    @property
    def tavily_api_key(self) -> str:
        return os.getenv("TAVILY_API_KEY", "")

    @property
    def mysql_url(self) -> str:
        return os.getenv("MYSQL_URL", "mysql+pymysql://root:password@localhost:3306/finhelper")

    @property
    def redis_url(self) -> str:
        return os.getenv("REDIS_URL", "redis://localhost:6379/0")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    加载配置，优先读 config/ 目录下的分文件，
    fallback 到根目录的 config.yaml。
    """
    config_file = CONFIG_DIR / "config.yaml"
    if not config_file.exists():
        # fallback：根目录的单文件config
        config_file = ROOT_DIR / "config.yaml"
    if not config_file.exists():
        raise FileNotFoundError(f"找不到配置文件，检查 {CONFIG_DIR} 或 {ROOT_DIR}")

    with open(config_file, encoding="utf-8") as f:
        raw = yaml.load(f, Loader=_IncludeLoader)

    s = Settings(**raw)
    s.set_raw(raw)
    return s


settings = get_settings()
