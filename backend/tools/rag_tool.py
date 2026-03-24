"""
rag_tool.py - 第3层：RAG 检索 Tool
- Embedding 用本地 BGE 模型，不需要 OpenAI Key
- 全异步实现，支持并发请求
- 混合检索：向量检索 + BM25 关键词检索，解决表格数字语义稀疏问题
- 依赖注入，方便单元测试
"""
from __future__ import annotations
import asyncio
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import Chroma

from backend.config.settings import RAGDocTypeConfig, KnowledgeBaseConfig
from backend.config.logger import get_logger, timer

log = get_logger("rag_tool")

_embeddings: Optional[HuggingFaceBgeEmbeddings] = None

# BM25索引缓存：{collection_name: (corpus, docs)}
_bm25_cache: dict = {}


def get_embeddings() -> HuggingFaceBgeEmbeddings:
    global _embeddings
    if _embeddings is None:
        log.info("加载 BGE Embedding 模型...")
        _embeddings = HuggingFaceBgeEmbeddings(
            model_name="BAAI/bge-small-zh-v1.5",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        log.info("BGE 模型加载完成")
    return _embeddings


def build_vectorstore(persist_dir: str, collection_name: str) -> Chroma:
    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embeddings(),
        persist_directory=persist_dir,
    )


def _build_bm25_index(vectorstore: Chroma):
    """
    构建BM25索引，从Chroma向量库里取出所有文档。
    首次构建后缓存，避免重复构建。
    """
    from rank_bm25 import BM25Okapi
    import jieba

    collection_name = vectorstore._collection.name
    if collection_name in _bm25_cache:
        return _bm25_cache[collection_name]

    log.info("构建BM25索引...", extra={"collection": collection_name})
    try:
        # 从Chroma取出所有文档
        all_docs = vectorstore._collection.get(include=["documents", "metadatas"])
        docs     = all_docs["documents"] or []
        metas    = all_docs["metadatas"] or []

        if not docs:
            log.warning("向量库为空，BM25索引为空")
            return None

        # 中文分词
        tokenized = [list(jieba.cut(d)) for d in docs]
        bm25      = BM25Okapi(tokenized)

        _bm25_cache[collection_name] = (bm25, docs, metas, tokenized)
        log.info("BM25索引构建完成", extra={"docs": len(docs)})
        return _bm25_cache[collection_name]

    except Exception as e:
        log.warning(f"BM25索引构建失败，降级纯向量检索: {e}")
        return None


def _bm25_search(query: str, vectorstore: Chroma, top_k: int,
                 filter_doc_type: str | None) -> list[str]:
    """BM25关键词检索，返回top_k个chunk。"""
    import jieba

    cache = _build_bm25_index(vectorstore)
    if not cache:
        return []

    bm25, docs, metas, _ = cache
    query_tokens = list(jieba.cut(query))
    scores       = bm25.get_scores(query_tokens)

    # 按score排序，过滤doc_type
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    results = []
    for idx, score in ranked:
        if score <= 0:
            break
        if filter_doc_type and filter_doc_type != "default":
            meta = metas[idx] if idx < len(metas) else {}
            if meta.get("doc_type") != filter_doc_type:
                continue
        results.append(docs[idx])
        if len(results) >= top_k:
            break

    return results


def _is_duplicate(content: str, vectorstore: Chroma, threshold: float) -> bool:
    try:
        results = vectorstore.similarity_search_with_score(content[:200], k=1)
        if results:
            _, score = results[0]
            similarity = 1 - score
            return similarity >= threshold
    except Exception:
        pass
    return False


async def ingest_pdf(
    pdf_path: str,
    doc_type: str,
    rag_cfg: RAGDocTypeConfig,
    kb_cfg: KnowledgeBaseConfig,
    vectorstore: Chroma,
) -> int:
    log.info("开始入库", extra={"file": Path(pdf_path).name,
                                "doc_type": doc_type,
                                "chunk_size": rag_cfg.chunk_size})

    def _load_and_split():
        pages  = PyPDFLoader(pdf_path).load()
        chunks = RecursiveCharacterTextSplitter(
            chunk_size=rag_cfg.chunk_size,
            chunk_overlap=rag_cfg.overlap,
            separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""],
        ).split_documents(pages)
        return pages, chunks

    with timer("PDF加载+切割", log):
        pages, chunks = await asyncio.to_thread(_load_and_split)

    log.info("切割完成", extra={"pages": len(pages), "chunks": len(chunks)})

    before = len(chunks)
    chunks = [c for c in chunks if len(c.page_content.strip()) >= kb_cfg.min_chunk_length]
    log.info("长度过滤", extra={"before": before, "after": len(chunks)})

    source      = Path(pdf_path).name
    dedup_chunks = []
    skipped     = 0
    for c in chunks:
        if _is_duplicate(c.page_content, vectorstore, kb_cfg.similarity_threshold):
            skipped += 1
            continue
        c.metadata.update({"doc_type": doc_type, "source": source})
        dedup_chunks.append(c)

    if skipped:
        log.info("去重过滤", extra={"skipped": skipped, "kept": len(dedup_chunks)})

    if not dedup_chunks:
        log.info("无新内容需要入库")
        return 0

    with timer("向量化入库", log):
        await asyncio.to_thread(vectorstore.add_documents, dedup_chunks)

    # 入库后清除BM25缓存，下次检索时重建
    _bm25_cache.pop(vectorstore._collection.name, None)

    log.info("入库完成", extra={"chunks": len(dedup_chunks)})
    return len(dedup_chunks)


async def rag_tool(
    query: str,
    doc_type: str,
    rag_cfg: RAGDocTypeConfig,
    vectorstore: Chroma,
) -> list[str]:
    """
    混合RAG检索（向量检索 + BM25关键词检索）。

    策略：
    - 向量检索：语义相似，擅长自然语言问题
    - BM25检索：关键词匹配，擅长精确数字/专有名词
    - 结果去重合并，向量结果优先，BM25补充

    Args:
        query:       用户问题
        doc_type:    限制文档类型，"default" 不限制
        rag_cfg:     RAG 参数
        vectorstore: Chroma 实例
    Returns:
        按相关度排序的 chunk 列表
    """
    log.info("开始检索", extra={"query": query[:60], "top_k": rag_cfg.top_k})

    filter_dict = {"doc_type": doc_type} if doc_type != "default" else None
    half_k      = max(rag_cfg.top_k // 2, 2)

    # 1. 向量检索（取一半配额）
    with timer("向量检索", log):
        vec_docs = await vectorstore.asimilarity_search(
            query, k=half_k, filter=filter_dict
        )
    vec_chunks = [d.page_content for d in vec_docs]

    # 2. BM25检索（取另一半配额，在线程池运行避免阻塞）
    try:
        bm25_chunks = await asyncio.to_thread(
            _bm25_search, query, vectorstore, half_k, doc_type
        )
    except Exception as e:
        log.warning(f"BM25检索失败，仅用向量结果: {e}")
        bm25_chunks = []

    # 3. 去重合并：向量结果优先，BM25补充不重复的
    seen   = set(vec_chunks)
    merged = list(vec_chunks)
    for c in bm25_chunks:
        if c not in seen:
            merged.append(c)
            seen.add(c)

    # 4. 截取top_k
    chunks = merged[:rag_cfg.top_k]

    log.info("检索完成", extra={
        "returned": len(chunks),
        "vec": len(vec_chunks),
        "bm25_new": len(chunks) - len(vec_chunks),
    })
    return chunks
