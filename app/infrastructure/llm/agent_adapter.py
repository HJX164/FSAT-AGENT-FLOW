"""Agent 模型适配器。"""

from __future__ import annotations

from typing import Any, Sequence

from app.infrastructure.llm.model_router import ModelRouter


class AgentLLMAdapter:

    def __init__(self, router: ModelRouter, model_preference: str | None = None) -> None:
        self._router = router
        self._model_preference = model_preference
        self.last_model_id: str | None = None
        self.last_usage: dict[str, Any] | None = None

    async def acomplete(self, messages: Sequence[dict[str, Any]], **kwargs: Any) -> str:
        resp = await self._router.chat(
            list(messages),
            model_preference=kwargs.pop("model_preference", self._model_preference),
            **kwargs,
        )
        self.last_model_id = resp.model_id
        self.last_usage = resp.usage
        return resp.content

    async def ainvoke(self, input: Any, **kwargs: Any) -> str:
        if isinstance(input, list):
            messages = input
        else:
            messages = [{"role": "user", "content": str(input)}]
        return await self.acomplete(messages, **kwargs)


class AgentModelRouterAdapter:

    def __init__(self, router: ModelRouter, model_preference: str | None = None) -> None:
        self._router = router
        self._model_preference = model_preference

    def get_llm(self, purpose: str) -> AgentLLMAdapter:
        _ = purpose
        return AgentLLMAdapter(self._router, model_preference=self._model_preference)
