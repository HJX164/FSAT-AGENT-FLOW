"""RAG 检索工具。"""

from __future__ import annotations

from typing import Any

from app.core.rag.runtime import retrieve_contexts
from app.core.tools.base import BaseTool, ToolParameter


class RAGSearchTool(BaseTool):

    def __init__(self, top_k: int = 5) -> None:
        super().__init__()
        self.name = "rag_search"
        self.description = "检索已入库文档知识片段，适合回答与上传资料相关的问题。"
        self.parameters = [
            ToolParameter(
                name="query",
                type="string",
                description="要检索的用户问题或关键词",
                required=True,
            )
        ]
        self._top_k = top_k

    async def execute(self, **kwargs: Any) -> str:
        query = str(
            kwargs.get("query")
            or kwargs.get("user_query")
            or kwargs.get("hint")
            or ""
        ).strip()
        if not query:
            raise ValueError("参数 query 不能为空")
        contexts = await retrieve_contexts(query, top_k=self._top_k)
        if not contexts:
            return "未检索到相关文档片段。"
        lines = []
        for i, item in enumerate(contexts, start=1):
            lines.append(f"[{i}] id={item.id} score={item.score:.4f}\n{item.content}")
        return "\n\n".join(lines)
