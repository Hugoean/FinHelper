"""
main.py - 启动入口（这个文件以后不需要改）
所有逻辑都在：
  container.py → 依赖初始化
  stream.py    → 流式生成
  routes/      → 路由
"""
from __future__ import annotations
import os
os.environ.pop("SSL_CERT_FILE", None)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from backend.api.container import init, teardown
from backend.api.routes.chat import router as chat_router
from backend.api.routes.ingest import router as ingest_router
from backend.api.routes.health import router as health_router
from backend.config.logger import get_logger

log = get_logger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init()
    yield
    teardown()


app = FastAPI(title="FinHelper API", version="3.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    log.info("HTTP", extra={"method": request.method,
                             "path": request.url.path,
                             "status": response.status_code,
                             "ms": f"{ms:.0f}"})
    return response


app.include_router(chat_router)
app.include_router(ingest_router)
app.include_router(health_router)


if __name__ == "__main__":
    import uvicorn
    from backend.config.settings import get_settings
    s = get_settings()
    uvicorn.run("backend.api.main:app",
                host=s.server.host, port=s.server.port,
                reload=s.server.reload, log_level=s.server.log_level)
