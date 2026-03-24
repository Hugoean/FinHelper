"""routes/chat.py - /chat 路由"""
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from backend.config.logger import get_logger
from backend.api.stream import chat_stream
from backend.api.container import get_state

log = get_logger("route.chat")
router = APIRouter()


class ChatRequest(BaseModel):
    query:        str
    session_id:   str  = "default"
    chat_history: list = []


@router.post("/chat")
async def chat(req: ChatRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query 不能为空")
    log.info("对话请求", extra={"query": req.query[:60], "session": req.session_id})
    return StreamingResponse(
        chat_stream(req.query, req.session_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.delete("/memory/{session_id}")
async def clear_memory(session_id: str):
    get_state()["memory"].clear_session(session_id)
    return {"ok": True, "session_id": session_id}
