"""
search_tool.py - 第3层：实时搜索 Tool
- Tavily API 实时搜索
- Redis 缓存结果（TTL=1h），避免重复计费
- 全异步实现
"""
from __future__ import annotations
import asyncio
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config.logger import get_logger, timer

log = get_logger("search_tool")


def _cache_key(query: str) -> str:
    """生成 Redis 缓存 key。"""
    h = hashlib.md5(query.encode()).hexdigest()[:12]
    return f"search:{h}"


async def _get_from_cache(redis_client, key: str) -> list[dict] | None:
    """从 Redis 取缓存结果，不存在返回 None。"""
    try:
        data = await redis_client.get(key)
        if data:
            log.debug("命中缓存", extra={"key": key})
            return json.loads(data)
    except Exception as e:
        log.warning(f"Redis 读取失败: {e}")
    return None


async def _set_cache(redis_client, key: str, results: list[dict], ttl: int):
    """写入 Redis 缓存。"""
    try:
        await redis_client.setex(key, ttl, json.dumps(results, ensure_ascii=False))
    except Exception as e:
        log.warning(f"Redis 写入失败: {e}")


async def search_tool(
    query: str,
    tavily_client,
    max_results: int = 5,
    search_depth: str = "basic",
    redis_client=None,
    cache_ttl: int = 3600,
) -> list[dict]:
    """
    实时搜索 Tool（异步版）。
    先查 Redis 缓存，没有再调 Tavily API。

    Args:
        query:        搜索关键词
        tavily_client: TavilyClient 实例（依赖注入）
        max_results:  最多返回条数
        search_depth: "basic" 或 "advanced"
        redis_client: aioredis 客户端（可选，None 时跳过缓存）
        cache_ttl:    缓存时间（秒）
    Returns:
        list[dict]，每条包含 title/url/content/score
    """
    log.info("开始搜索", extra={"query": query[:60], "max_results": max_results})

    # 1. 查缓存
    if redis_client:
        key = _cache_key(query)
        cached = await _get_from_cache(redis_client, key)
        if cached is not None:
            log.info("缓存命中，跳过API调用", extra={"count": len(cached)})
            return cached

    # 2. 调 Tavily API（同步SDK放线程池）
    with timer("Tavily搜索", log):
        def _search():
            return tavily_client.search(
                query=query,
                max_results=max_results,
                search_depth=search_depth,
            )
        response = await asyncio.to_thread(_search)

    # 3. 解析结果
    results = [
        {
            "title":   r.get("title", ""),
            "url":     r.get("url", ""),
            "content": r.get("content", ""),
            "score":   r.get("score", 0.0),
        }
        for r in response.get("results", [])
    ]

    log.info("搜索完成", extra={"returned": len(results)})

    # 4. 写缓存
    if redis_client and results:
        await _set_cache(redis_client, key, results, cache_ttl)

    return results


def format_search_results(results: list[dict]) -> str:
    """把搜索结果格式化为 Prompt 可用的字符串。"""
    if not results:
        return "未找到相关信息。"
    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"[{i}] {r['title']}")
        lines.append(f"来源：{r['url']}")
        lines.append(r['content'][:300])
        lines.append("")
    return "\n".join(lines)
