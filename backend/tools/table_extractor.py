"""
table_extractor.py - PDF表格提取
放到：backend/tools/table_extractor.py
用camelot提取财务表格，整表作为一个chunk存入知识库
解决：PyPDF只提取文字，表格数字全部丢失的问题
"""
from __future__ import annotations
import asyncio
from pathlib import Path
from typing import Optional

from backend.config.logger import get_logger, timer

log = get_logger("table_extractor")


def _extract_tables_sync(pdf_path: str, pages: str = "all") -> list[dict]:
    """
    同步提取PDF中所有表格。
    返回：[{"page": N, "content": "表格文字", "shape": (rows, cols)}]
    """
    import camelot
    results = []
    try:
        # lattice模式：有边框的表格（财务报表）
        tables = camelot.read_pdf(pdf_path, pages=pages, flavor="lattice")
        log.info("lattice模式", extra={"tables": len(tables)})
        for t in tables:
            if t.parsing_report.get("accuracy", 0) < 50:
                continue  # 准确率太低的跳过
            content = _table_to_text(t.df)
            if len(content.strip()) < 20:
                continue
            results.append({
                "page": t.parsing_report.get("page", 0),
                "content": content,
                "shape": t.df.shape,
                "accuracy": t.parsing_report.get("accuracy", 0),
                "flavor": "lattice",
            })
    except Exception as e:
        log.warning(f"lattice模式失败: {e}")

    # stream模式：无边框的表格（文字对齐型）
    try:
        tables2 = camelot.read_pdf(pdf_path, pages=pages, flavor="stream")
        log.info("stream模式", extra={"tables": len(tables2)})
        for t in tables2:
            if t.parsing_report.get("accuracy", 0) < 60:
                continue
            content = _table_to_text(t.df)
            if len(content.strip()) < 20:
                continue
            # 避免与lattice结果重复（同一页同shape）
            duplicate = any(
                r["page"] == t.parsing_report.get("page", 0) and r["shape"] == t.df.shape
                for r in results
            )
            if not duplicate:
                results.append({
                    "page": t.parsing_report.get("page", 0),
                    "content": content,
                    "shape": t.df.shape,
                    "accuracy": t.parsing_report.get("accuracy", 0),
                    "flavor": "stream",
                })
    except Exception as e:
        log.warning(f"stream模式失败: {e}")

    log.info("表格提取完成", extra={"total": len(results)})
    return results


def _table_to_text(df) -> str:
    """
    DataFrame转文字，保留数字和标签。
    格式：第一行作为表头，后续行用 | 分隔。
    """
    rows = []
    for i, row in df.iterrows():
        cells = [str(c).strip().replace("\n", " ") for c in row]
        cells = [c for c in cells if c]  # 去掉空格
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


async def extract_tables(pdf_path: str) -> list[dict]:
    """异步提取PDF表格（包装同步函数）。"""
    log.info("开始提取表格", extra={"file": Path(pdf_path).name})
    with timer("表格提取", log):
        results = await asyncio.to_thread(_extract_tables_sync, pdf_path)
    return results


async def ingest_tables(
    pdf_path: str,
    doc_type: str,
    vectorstore,
    min_length: int = 30,
) -> int:
    """
    提取PDF表格并入库。
    表格作为独立chunk，metadata标记table=True方便后续过滤。
    """
    from langchain_core.documents import Document

    tables = await extract_tables(pdf_path)
    if not tables:
        log.info("未提取到有效表格")
        return 0

    source = Path(pdf_path).name
    # 从文件名提取银行名称作为语义前缀
    bank_name = Path(pdf_path).stem.split("2025")[0].strip()

    docs = []
    for t in tables:
        if len(t["content"]) < min_length:
            continue
        # 加语义前缀：帮助向量检索时能匹配到正确表格
        prefix = f"【{bank_name} 第{t['page']}页 财务数据表格】\n"
        content_with_prefix = prefix + t["content"]

        docs.append(Document(
            page_content=content_with_prefix,
            metadata={
                "doc_type": doc_type,
                "source":   source,
                "page":     t["page"],
                "is_table": True,
                "accuracy": t["accuracy"],
                "flavor":   t["flavor"],
            }
        ))

    if not docs:
        return 0

    await asyncio.to_thread(vectorstore.add_documents, docs)
    log.info("表格入库完成", extra={"tables": len(docs)})
    return len(docs)
