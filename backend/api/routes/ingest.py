"""routes/ingest.py - /ingest 路由"""
from pathlib import Path
from fastapi import APIRouter, HTTPException, UploadFile, File
from pydantic import BaseModel
from backend.config.logger import get_logger
from backend.graph.graph import run_ingest
from backend.api.container import get_state

log = get_logger("route.ingest")
router = APIRouter()
MAX_UPLOAD_MB = 50

ROOT = Path(__file__).parent.parent.parent


class IngestResponse(BaseModel):
    success:  bool
    chunks:   int
    doc_type: str
    filename: str
    error:    str = ""


@router.post("/ingest", response_model=list[IngestResponse])
async def ingest(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="请上传至少一个文件")
    tmp_dir = ROOT / "data" / "tmp_uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    pdf_paths = []
    for f in files:
        if not f.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"{f.filename} 不是PDF")
        content = await f.read()
        if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(status_code=413, detail=f"超过{MAX_UPLOAD_MB}MB限制")
        tmp_path = tmp_dir / f.filename
        tmp_path.write_bytes(content)
        pdf_paths.append(str(tmp_path))
    results = await run_ingest(pdf_paths, get_state()["ingest_graph"])
    for p in pdf_paths:
        Path(p).unlink(missing_ok=True)
    return [IngestResponse(success=r.success, chunks=r.chunks_written,
                           doc_type=r.doc_type, filename=r.source, error=r.error)
            for r in results]
