"""
ingest_agent.py - 第4层：数据接入 Agent
职责：语义判断文件类型 → 调对应处理 Tool 入库
独立链路，与对话链路完全不共享状态
"""
from __future__ import annotations
import asyncio
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.vectorstores import Chroma

from backend.config.settings import Settings
from backend.config.logger import get_logger, AgentTracer, timer
from backend.tools.rag_tool import ingest_pdf

log = get_logger("ingest")

DOC_TYPES = ["annual_report", "fund_prospectus", "regulation", "web_content"]

CLASSIFY_PROMPT = """你是金融文档分类器。
根据文件名和文件前500字，判断文件类型。
只能返回以下四个值之一，不要输出任何其他内容：
annual_report
fund_prospectus
regulation
web_content

annual_report：含"年报""年度报告""资产负债表""营业收入""归母净利润"等
fund_prospectus：含"基金合同""份额""申购""赎回""基金管理人"等
regulation：含"中国证监会""银保监""第X条""发布日期""根据《"等
web_content：无法归入以上三类的URL或纯文本"""


@dataclass
class IngestResult:
    doc_type: str
    chunks_written: int
    source: str
    success: bool
    error: str = ""


class IngestAgent:
    """
    Ingest Agent：文件类型判断 + 入库。

    为什么是 Agent 而不是 Tool：
    同一份 PDF 可能是年报也可能是招股书，
    规则写不完，需要 LLM 语义判断，所以是 Agent。
    但处理函数（切割/向量化）是确定性操作，用纯代码 Tool。
    """

    def __init__(
        self,
        llm: ChatOpenAI,
        vectorstore: Chroma,
        settings: Settings,
    ):
        self._llm = llm
        self._vs  = vectorstore
        self._s   = settings
        self._tracer = AgentTracer("ingest")

    async def _classify(self, filename: str, preview: str) -> str:
        """用 LLM 判断文件类型，失败时降级为 web_content。"""
        try:
            resp = await self._llm.ainvoke([
                SystemMessage(content=CLASSIFY_PROMPT),
                HumanMessage(content=f"文件名：{filename}\n\n前500字：{preview[:500]}"),
            ])
            doc_type = resp.content.strip().lower()
            if doc_type not in DOC_TYPES:
                log.warning(f"分类结果异常: {doc_type!r}，降级为 web_content")
                return "web_content"
            return doc_type
        except Exception as e:
            log.error(f"分类失败: {e}，降级为 web_content")
            return "web_content"

    async def ingest(self, pdf_path: str) -> IngestResult:
        """
        处理单个 PDF 文件入库。

        Args:
            pdf_path: PDF 文件路径
        Returns:
            IngestResult
        """
        filename = Path(pdf_path).name
        self._tracer.start(filename)

        # 1. 读取预览文本
        try:
            def _read_preview():
                from langchain_community.document_loaders import PyPDFLoader
                pages = PyPDFLoader(pdf_path).load()
                return " ".join(p.page_content for p in pages[:2])[:500]

            with timer("读取预览", log):
                preview = await asyncio.to_thread(_read_preview)
        except Exception as e:
            log.error(f"读取文件失败: {e}")
            return IngestResult(
                doc_type="unknown", chunks_written=0,
                source=filename, success=False, error=str(e)
            )

        # 2. 判断文件类型
        with timer("文件类型判断", log):
            doc_type = await self._classify(filename, preview)
        self._tracer.tool_call("classify", {"doc_type": doc_type})
        log.info("文件类型判断完成", extra={"doc_type": doc_type, "file": filename})

        # 3. 调对应处理 Tool 入库
        rag_cfg = self._s.rag.get_doc_config(doc_type)
        kb_cfg  = self._s.knowledge_base
        self._tracer.tool_call("ingest_pdf", {"doc_type": doc_type})

        try:
            n = await ingest_pdf(pdf_path, doc_type, rag_cfg, kb_cfg, self._vs)
            self._tracer.tool_result("ingest_pdf", {"chunks": n})
            self._tracer.end(f"入库完成 {n} chunks")
            return IngestResult(
                doc_type=doc_type, chunks_written=n,
                source=filename, success=True
            )
        except Exception as e:
            self._tracer.error(str(e))
            return IngestResult(
                doc_type=doc_type, chunks_written=0,
                source=filename, success=False, error=str(e)
            )

    async def ingest_batch(self, pdf_paths: list[str]) -> list[IngestResult]:
        """批量入库，并发处理。"""
        log.info("批量入库开始", extra={"count": len(pdf_paths)})
        tasks = [self.ingest(p) for p in pdf_paths]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        ok = sum(1 for r in results if isinstance(r, IngestResult) and r.success)
        log.info("批量入库完成", extra={"total": len(pdf_paths), "success": ok})
        return [r for r in results if isinstance(r, IngestResult)]
