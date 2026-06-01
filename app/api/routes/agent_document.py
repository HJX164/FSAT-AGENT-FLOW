"""文档向量入库接口。"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, File, HTTPException, UploadFile
from loguru import logger

from app.core.rag.runtime import get_vector_index, index_chunks
from app.etl import ETLPipeline
from app.models.schemas import DocumentUploadResponse

router = APIRouter(tags=["documents"])


@router.post("/documents/index", response_model=DocumentUploadResponse)
async def index_document(
    file: UploadFile = File(..., description="上传并写入 RAG 向量索引的文件"),
) -> DocumentUploadResponse:
    doc_id = str(uuid.uuid4())
    filename = file.filename or "unnamed"
    try:
        raw = await file.read()
        etl = await ETLPipeline().run_bytes(
            raw,
            filename=filename,
            mime_type=file.content_type,
        )
        if not etl.chunks:
            raise HTTPException(status_code=422, detail="文档未解析出可索引文本")

        index_chunks(
            document_id=doc_id,
            filename=filename,
            chunks=etl.chunks,
            extra_metadata={"mime_type": file.content_type or ""},
        )
        return DocumentUploadResponse(
            document_id=doc_id,
            filename=filename,
            status="indexed",
            chunk_count=len(etl.chunks),
            message=f"已写入向量索引，当前索引片段数={get_vector_index().count()}",
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("/documents/index 失败: {}", exc)
        raise HTTPException(status_code=500, detail=f"文档向量入库失败: {exc!s}") from exc
