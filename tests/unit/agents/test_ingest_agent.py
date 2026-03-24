"""tests/unit/agents/test_ingest_agent.py"""
import asyncio
import sys
from pathlib import Path
from unittest.mock import MagicMock, AsyncMock, patch

ROOT = Path(__file__).parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.agents.ingest_agent import IngestAgent


def _make_agent(classify_resp="annual_report"):
    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=MagicMock(content=classify_resp))
    vs = MagicMock()
    settings = MagicMock()
    settings.rag.get_doc_config.return_value = MagicMock(
        chunk_size=500, overlap=50, top_k=4, rerank_top_n=2
    )
    settings.knowledge_base.min_chunk_length = 50
    settings.knowledge_base.similarity_threshold = 0.95
    return IngestAgent(llm=llm, vectorstore=vs, settings=settings)


def test_classify_annual_report():
    agent = _make_agent("annual_report")
    result = asyncio.run(agent._classify("平安银行2023年报.pdf", "营业收入 净利润 资产负债表"))
    assert result == "annual_report"
    print("✓ test_classify_annual_report")


def test_classify_invalid_falls_back():
    agent = _make_agent("不知道是啥")
    result = asyncio.run(agent._classify("unknown.pdf", "随便一些文字"))
    assert result == "web_content"
    print("✓ test_classify_invalid_falls_back")


def test_ingest_success(tmp_path):
    agent = _make_agent("annual_report")
    fake_pdf = str(tmp_path / "test.pdf")

    from langchain_core.documents import Document
    mock_pages = [Document(page_content="平安银行净利润464亿", metadata={"page": 0})]

    with patch("backend.agents.ingest_agent.asyncio.to_thread", new=AsyncMock(return_value=" ".join(p.page_content for p in mock_pages))), \
         patch("backend.agents.ingest_agent.ingest_pdf", new=AsyncMock(return_value=5)):
        result = asyncio.run(agent.ingest(fake_pdf))

    assert result.success
    assert result.doc_type == "annual_report"
    assert result.chunks_written == 5
    print("✓ test_ingest_success")


def test_ingest_file_read_error():
    agent = _make_agent()
    with patch("backend.agents.ingest_agent.asyncio.to_thread", side_effect=Exception("文件读取失败")):
        result = asyncio.run(agent.ingest("/不存在/fake.pdf"))
    assert not result.success
    assert result.error != ""
    print("✓ test_ingest_file_read_error")


def test_ingest_batch(tmp_path):
    agent = _make_agent("fund_prospectus")

    with patch("backend.agents.ingest_agent.asyncio.to_thread", new=AsyncMock(return_value="基金申购赎回费率")), \
         patch("backend.agents.ingest_agent.ingest_pdf", new=AsyncMock(return_value=3)):
        pdfs = [str(tmp_path / f"{i}.pdf") for i in range(3)]
        results = asyncio.run(agent.ingest_batch(pdfs))

    assert len(results) == 3
    assert all(r.success for r in results)
    print(f"✓ test_ingest_batch ({len(results)} files)")


if __name__ == "__main__":
    import tempfile
    test_classify_annual_report()
    test_classify_invalid_falls_back()
    with tempfile.TemporaryDirectory() as d:
        test_ingest_success(Path(d))
        test_ingest_file_read_error()
        test_ingest_batch(Path(d))
    print("\n全部通过")
