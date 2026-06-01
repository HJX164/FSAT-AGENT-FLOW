"""RAG 运行时装配。"""

from __future__ import annotations

import uuid
from typing import Any

from loguru import logger

from app.core.rag.generator import RAGGenerator
from app.core.rag.reranker import Reranker
from app.core.rag.retriever import MultiRetriever
from app.infrastructure.llm.agent_adapter import AgentLLMAdapter
from app.infrastructure.llm.model_router import ModelRouter
from app.infrastructure.vectordb.local_index import HashEmbeddingModel, LocalVectorIndex
from app.models.schemas import RetrievalResult

_embedding = HashEmbeddingModel()
_index = LocalVectorIndex()
_retriever: MultiRetriever | None = None


def get_vector_index() -> LocalVectorIndex:
    return _index


def get_embedding_model() -> HashEmbeddingModel:
    return _embedding


def get_retriever() -> MultiRetriever:
    global _retriever
    if _retriever is None:
        _retriever = MultiRetriever(_index, _embedding)
    _retriever.register_keyword_documents(_index.id_to_text())
    return _retriever


def index_chunks(
    *,
    document_id: str,
    filename: str,
    chunks: list[str],
    extra_metadata: dict[str, Any] | None = None,
) -> list[str]:
    ids: list[str] = []
    vectors: list[list[float]] = []
    metadatas: list[dict[str, Any]] = []
    for i, chunk in enumerate(chunks):
        chunk_id = f"{document_id}_{i}_{uuid.uuid4().hex[:8]}"
        ids.append(chunk_id)
        vectors.append(_embedding.embed_query(chunk))
        metadatas.append(
            {
                "document_id": document_id,
                "filename": filename,
                "chunk_index": i,
                **(extra_metadata or {}),
            }
        )
    _index.add_documents(ids=ids, texts=chunks, vectors=vectors, metadatas=metadatas)
    get_retriever().register_keyword_documents(_index.id_to_text())
    return ids


async def retrieve_contexts(query: str, top_k: int = 5, mode: str = "hybrid") -> list[RetrievalResult]:
    retriever = get_retriever()
    contexts = await retriever.retrieve(query, top_k=top_k, mode=mode)
    if not contexts:
        return []
    try:
        return await Reranker().rerank(query, contexts, top_k=top_k)
    except Exception as exc:
        logger.warning("Reranker 不可用，使用原始检索结果: {}", exc)
        return contexts[:top_k]


def build_rag_generator(router: ModelRouter, model_preference: str | None = None) -> RAGGenerator:
    llm = AgentLLMAdapter(router, model_preference=model_preference)
    return RAGGenerator(llm=llm, model_name=model_preference)
