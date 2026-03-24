"""tests/unit/tools/test_rag_tool.py"""
import asyncio
import sys
from pathlib import Path
from unittest.mock import MagicMock, AsyncMock, patch

ROOT = Path(__file__).parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config.settings import RAGDocTypeConfig, KnowledgeBaseConfig


def _make_rag_cfg():
    return RAGDocTypeConfig(chunk_size=500, overlap=50, top_k=4, rerank_top_n=2)

def _make_kb_cfg():
    return KnowledgeBaseConfig(min_chunk_length=50, similarity_threshold=0.95)


def test_rag_tool_returns_chunks():
    import backend.tools.rag_tool as rt
    with patch.object(rt, "get_embeddings", return_value=MagicMock()):
        vs = MagicMock()
        vs.asimilarity_search = AsyncMock(
            return_value=[MagicMock(page_content=f"chunk_{i}") for i in range(4)]
        )
        result = asyncio.run(rt.rag_tool("净利润是多少", "annual_report", _make_rag_cfg(), vs))
        assert isinstance(result, list) and len(result) == 4
        print("✓ test_rag_tool_returns_chunks")


def test_rag_tool_with_doc_type_filter():
    import backend.tools.rag_tool as rt
    with patch.object(rt, "get_embeddings", return_value=MagicMock()):
        vs = MagicMock()
        vs.asimilarity_search = AsyncMock(return_value=[])
        asyncio.run(rt.rag_tool("利率", "annual_report", _make_rag_cfg(), vs))
        call_kwargs = vs.asimilarity_search.call_args[1]
        assert call_kwargs.get("filter") == {"doc_type": "annual_report"}
        print("✓ test_rag_tool_with_doc_type_filter")


def test_rag_tool_default_no_filter():
    import backend.tools.rag_tool as rt
    with patch.object(rt, "get_embeddings", return_value=MagicMock()):
        vs = MagicMock()
        vs.asimilarity_search = AsyncMock(return_value=[])
        asyncio.run(rt.rag_tool("你好", "default", _make_rag_cfg(), vs))
        call_kwargs = vs.asimilarity_search.call_args[1]
        assert call_kwargs.get("filter") is None
        print("✓ test_rag_tool_default_no_filter")


def test_ingest_filters_short_chunks(tmp_path):
    import backend.tools.rag_tool as rt
    from langchain_core.documents import Document
    with patch.object(rt, "get_embeddings", return_value=MagicMock()), \
         patch("backend.tools.rag_tool.PyPDFLoader") as mock_loader, \
         patch("backend.tools.rag_tool.RecursiveCharacterTextSplitter") as mock_splitter:
        mock_loader.return_value.load.return_value = [
            Document(page_content="a" * 100, metadata={"page": 0}),
            Document(page_content="b" * 100, metadata={"page": 1}),
            Document(page_content="短", metadata={"page": 2}),
        ]
        mock_splitter.return_value.split_documents.side_effect = lambda d: d
        vs = MagicMock()
        vs.similarity_search_with_score.return_value = []
        vs.add_documents = MagicMock()
        n = asyncio.run(rt.ingest_pdf(
            str(tmp_path / "test.pdf"), "annual_report",
            _make_rag_cfg(), _make_kb_cfg(), vs
        ))
        assert n == 2
        print("✓ test_ingest_filters_short_chunks")


def test_ingest_dedup_skips_similar(tmp_path):
    import backend.tools.rag_tool as rt
    from langchain_core.documents import Document
    with patch.object(rt, "get_embeddings", return_value=MagicMock()), \
         patch("backend.tools.rag_tool.PyPDFLoader") as mock_loader, \
         patch("backend.tools.rag_tool.RecursiveCharacterTextSplitter") as mock_splitter:
        mock_loader.return_value.load.return_value = [
            Document(page_content="a" * 100, metadata={"page": 0}),
            Document(page_content="b" * 100, metadata={"page": 1}),
        ]
        mock_splitter.return_value.split_documents.side_effect = lambda d: d
        vs = MagicMock()
        vs.similarity_search_with_score.side_effect = [
            [(MagicMock(), 0.04)],  # chunk_0 相似度0.96 > 阈值，跳过
            [],                      # chunk_1 无相似，保留
        ]
        vs.add_documents = MagicMock()
        n = asyncio.run(rt.ingest_pdf(
            str(tmp_path / "test.pdf"), "annual_report",
            _make_rag_cfg(), _make_kb_cfg(), vs
        ))
        assert n == 1
        print("✓ test_ingest_dedup_skips_similar")


if __name__ == "__main__":
    test_rag_tool_returns_chunks()
    test_rag_tool_with_doc_type_filter()
    test_rag_tool_default_no_filter()
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        test_ingest_filters_short_chunks(Path(d))
        test_ingest_dedup_skips_similar(Path(d))
    print("\n全部通过")
