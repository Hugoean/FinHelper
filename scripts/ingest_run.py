"""
scripts/ingest_run.py v2 - 文字+表格一起入库
用法：python scripts/ingest_run.py data/raw_docs/平安银行2025年报.pdf
"""
from __future__ import annotations
import os
os.environ.pop("SSL_CERT_FILE", None)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv()

from backend.config.settings import get_settings
from backend.config.logger import get_logger
from backend.tools.rag_tool import build_vectorstore, ingest_pdf
from backend.tools.table_extractor import ingest_tables

log = get_logger("ingest_run")


async def main(pdf_path: str):
    s  = get_settings()
    vs = build_vectorstore(
        persist_dir=str(ROOT / s.chroma.persist_directory),
        collection_name=s.chroma.collection_docs,
    )

    print(f"\n{'='*50}")
    print(f"入库文件：{Path(pdf_path).name}")
    print(f"{'='*50}")

    # 1. 文字内容入库
    print("\n[1/2] 提取文字内容...")
    rag_cfg = s.rag.get_doc_config("annual_report")
    n_text = await ingest_pdf(pdf_path, "annual_report", rag_cfg, s.knowledge_base, vs)
    print(f"      文字 chunk: {n_text} 个")

    # 2. 表格内容入库
    print("\n[2/2] 提取财务表格（camelot）...")
    n_table = await ingest_tables(pdf_path, "annual_report", vs)
    print(f"      表格 chunk: {n_table} 个")

    print(f"\n{'='*50}")
    print(f"✅ 入库完成！文字 {n_text} + 表格 {n_table} = 共 {n_text+n_table} 个 chunk")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法：python scripts/ingest_run.py <PDF路径>")
        sys.exit(1)
    asyncio.run(main(sys.argv[1]))
