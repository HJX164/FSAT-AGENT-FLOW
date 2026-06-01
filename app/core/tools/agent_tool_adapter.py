"""Agent 工具适配器。"""

from __future__ import annotations

import json
from typing import Any

from app.core.tools.registry import ToolRegistry


class AgentToolRegistryAdapter:

    def __init__(self, registry: ToolRegistry) -> None:
        self._registry = registry

    def list_tool_names(self) -> list[str]:
        return [tool.name for tool in self._registry.get_all_tools()]

    async def invoke(self, name: str, arguments: dict[str, Any]) -> str:
        tool = self._registry.get_tool(name)
        result = await tool.execute(**arguments)
        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False, default=str)
