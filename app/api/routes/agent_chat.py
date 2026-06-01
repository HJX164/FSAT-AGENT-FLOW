"""Agent 对话接口。"""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from loguru import logger

from app.api.routes.chat import _build_router
from app.core.agent.orchestrator import AgentOrchestrator, InMemoryTracer, IntentContext
from app.core.intent.recognizer import IntentRecognizer
from app.core.memory.null_memory import NullMemory
from app.core.tools.agent_tool_adapter import AgentToolRegistryAdapter
from app.core.tools.builtin.calculator import CalculatorTool
from app.core.tools.rag_search_tool import RAGSearchTool
from app.core.tools.registry import ToolRegistry
from app.infrastructure.llm.agent_adapter import AgentModelRouterAdapter
from app.models.schemas import ChatRequest, ChatResponse

router = APIRouter(tags=["agent"])

_intent = IntentRecognizer()


def _choose_mode(user_text: str, requested_mode: str | None) -> str:
    if requested_mode in {"react", "plan_execute"}:
        return requested_mode
    plan_keywords = ("规划", "步骤", "方案", "先", "再", "然后", "对比", "总结")
    if any(k in user_text for k in plan_keywords):
        return "plan_execute"
    return "react"


def _build_tool_registry() -> AgentToolRegistryAdapter:
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(RAGSearchTool())
    return AgentToolRegistryAdapter(registry)


@router.post("/chat/agent", response_model=ChatResponse)
async def agent_chat(
    request: ChatRequest,
    mode: str | None = Query(default=None, description="react 或 plan_execute"),
    reflection: bool = Query(default=True, description="是否执行 Reflection 审查"),
) -> ChatResponse:
    try:
        user_text = request.messages[-1].content
        intent = await _intent.recognize(user_text)
        selected_mode = _choose_mode(user_text, mode)

        router_llm = _build_router()
        model_adapter = AgentModelRouterAdapter(router_llm, model_preference=request.model)
        tool_adapter = _build_tool_registry()

        config: dict[str, Any] = {
            "enable_reflection": reflection,
            "fallback_react_on_plan_failure": True,
            "react_max_steps": 6,
            "max_replan_attempts": 1,
            "reflection_min_quality": 60,
        }
        orchestrator = AgentOrchestrator(
            config=config,
            model_router=model_adapter,
            memory_manager=NullMemory(),
            tool_registry=tool_adapter,
            tracer=InMemoryTracer(),
        )

        session_id = request.conversation_id or str(uuid.uuid4())
        agent_resp = await orchestrator.run(
            user_input=user_text,
            session_id=session_id,
            mode=selected_mode,
            intent=IntentContext(
                intent=intent.intent,
                confidence=intent.confidence,
                slots=intent.slots,
                preferred_mode=selected_mode,
            ),
        )
        if not agent_resp.success and agent_resp.error:
            logger.warning("Agent 执行未成功: {}", agent_resp.error)

        return ChatResponse(
            id=str(uuid.uuid4()),
            model=request.model or "agent-orchestrator",
            content=agent_resp.answer or agent_resp.error or "",
            trace_id=agent_resp.trace_id,
            usage={
                "mode_used": agent_resp.mode_used,
                "degraded": agent_resp.degraded,
                "success": agent_resp.success,
                "steps": len(agent_resp.steps),
                "reflection": agent_resp.reflection.summary if agent_resp.reflection else None,
            },
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("/chat/agent 失败: {}", exc)
        raise HTTPException(status_code=500, detail=f"Agent 对话失败: {exc!s}") from exc
