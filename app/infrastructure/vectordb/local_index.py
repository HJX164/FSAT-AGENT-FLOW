"""本地向量索引。"""

from __future__ import annotations

import json
import math
import re
import threading
from dataclasses import dataclass
from hashlib import blake2b
from pathlib import Path
from typing import Any


class HashEmbeddingModel:

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed_query(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[\w\u4e00-\u9fff]+", text.lower())
        for token in tokens:
            digest = blake2b(token.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec


@dataclass
class _Entity:
    data: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return dict(self.data)


@dataclass
class _Hit:
    id: str
    distance: float
    entity: _Entity


class LocalVectorIndex:

    def __init__(self, path: Path | str = "data/vector_index.json") -> None:
        self._path = Path(path)
        self._lock = threading.RLock()
        self._items: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return
        self._items = {str(item["id"]): item for item in data.get("items", []) if "id" in item}

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"items": list(self._items.values())}
        self._path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def add_documents(
        self,
        *,
        ids: list[str],
        texts: list[str],
        vectors: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None:
        if not (len(ids) == len(texts) == len(vectors) == len(metadatas)):
            raise ValueError("ids/texts/vectors/metadatas 长度必须一致")
        with self._lock:
            for doc_id, text, vector, metadata in zip(ids, texts, vectors, metadatas, strict=True):
                self._items[doc_id] = {
                    "id": doc_id,
                    "text": text,
                    "embedding": vector,
                    "metadata": metadata,
                }
            self._save()

    def id_to_text(self) -> dict[str, str]:
        with self._lock:
            return {item_id: str(item.get("text", "")) for item_id, item in self._items.items()}

    def count(self) -> int:
        with self._lock:
            return len(self._items)

    @staticmethod
    def _l2(a: list[float], b: list[float]) -> float:
        return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b, strict=False)))

    def search(
        self,
        data: list[list[float]],
        anns_field: str,
        param: dict[str, Any],
        limit: int,
        output_fields: list[str] | None = None,
        **kwargs: Any,
    ) -> list[list[_Hit]]:
        _ = anns_field, param, output_fields, kwargs
        query_vector = data[0] if data else []
        with self._lock:
            ranked = sorted(
                self._items.values(),
                key=lambda item: self._l2(query_vector, list(item.get("embedding", []))),
            )[:limit]
        hits = [
            _Hit(
                id=str(item["id"]),
                distance=self._l2(query_vector, list(item.get("embedding", []))),
                entity=_Entity(
                    {
                        "id": item["id"],
                        "text": item.get("text", ""),
                        "metadata": item.get("metadata", {}),
                    }
                ),
            )
            for item in ranked
        ]
        return [hits]
