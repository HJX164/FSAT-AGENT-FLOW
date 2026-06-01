"""空记忆实现。"""

from __future__ import annotations

from typing import Any


class NullMemory:

    async def get_relevant(self, session_id: str, query: str, limit: int = 8) -> list[str]:
        _ = session_id, query, limit
        return []

    async def append_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        _ = session_id, role, content, metadata
