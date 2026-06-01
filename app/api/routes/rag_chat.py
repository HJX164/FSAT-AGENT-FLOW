"""RAG 对话接口。"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException, Query
from loguru import logger

from app.api.routes.chat import _build_router
from app.core.rag.runtime import build_rag_generator, retrieve_contexts
from app.models.schemas import ChatRequest, ChatResponse

router = APIRouter(tags=["rag"])


@router.post("/chat/rag", response_model=ChatResponse)
async def rag_chat(
    request: ChatRequest,
    top_k: int = Query(default=5, ge=1, le=20),
    mode: str = Query(default="hybrid", description="vector | keyword | hybrid"),
) -> ChatResponse:
    try:
        query = request.messages[-1].content
        contexts = await retrieve_contexts(query, top_k=top_k, mode=mode)
        generator = build_rag_generator(_build_router(), model_preference=request.model)
        rag_resp = await generator.generate(
            query=query,
            contexts=contexts,
            chat_history=[m.model_dump() for m in request.messages[:-1]],
        )
        return ChatResponse(
            id=str(uuid.uuid4()),
            model=rag_resp.model or request.model or "rag",
            content=rag_resp.answer,
            trace_id=None,
            usage={
                "context_count": len(contexts),
                "citations": [c.model_dump() for c in rag_resp.citations],
            },
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("/chat/rag 失败: {}", exc)
        raise HTTPException(status_code=500, detail=f"RAG 对话失败: {exc!s}") from exc
