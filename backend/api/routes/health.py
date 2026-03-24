"""routes/health.py - /health 路由"""
from fastapi import APIRouter
from backend.api.container import get_state

router = APIRouter()


@router.get("/health")
async def health():
    state = get_state()
    return {
        "status":       "ok",
        "version":      "3.2.0",
        "chat_graph":   "chat_graph"   in state,
        "ingest_graph": "ingest_graph" in state,
        "memory":       "memory"       in state,
    }
