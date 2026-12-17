from __future__ import annotations

from typing import Any
from urllib.parse import quote

import httpx

from law_usa.ai.packer import EvidencePack, EvidencePackRequest
from law_usa.retrieval.retriever import (
    CoverageStats,
    EvidenceItem,
    EvidenceQuery,
    EvidenceSearchResponse,
)


class LawUSAClient:
    """Synchronous HTTP SDK for AI workflows connecting to the law-in-usa FastAPI service."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        *,
        timeout: float = 15.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.Client(base_url=self._base_url, timeout=timeout)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> LawUSAClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def health(self) -> dict[str, Any]:
        resp = self._client.get("/health")
        resp.raise_for_status()
        return dict(resp.json())

    def search(self, query: EvidenceQuery) -> EvidenceSearchResponse:
        resp = self._client.post(
            "/v1/evidence/search",
            json=query.model_dump(mode="json", exclude_none=True),
        )
        resp.raise_for_status()
        return EvidenceSearchResponse.model_validate(resp.json())

    def pack_evidence(self, request: EvidencePackRequest) -> EvidencePack:
        resp = self._client.post(
            "/v1/evidence/pack",
            json=request.model_dump(mode="json", exclude_none=True),
        )
        resp.raise_for_status()
        return EvidencePack.model_validate(resp.json())

    def lookup_citation(
        self,
        citation: str,
        *,
        jurisdiction: str | None = None,
        limit: int = 10,
        include_full_text: bool = False,
    ) -> list[EvidenceItem]:
        params: dict[str, Any] = {
            "limit": limit,
            "include_full_text": include_full_text,
        }
        if jurisdiction:
            params["jurisdiction"] = jurisdiction
        resp = self._client.get(
            f"/v1/evidence/citation/{quote(citation, safe='')}",
            params=params,
        )
        resp.raise_for_status()
        payload = resp.json()
        return [EvidenceItem.model_validate(item) for item in payload.get("items", [])]

    def get_document(self, document_id: int) -> EvidenceItem | None:
        resp = self._client.get(f"/v1/evidence/documents/{int(document_id)}")
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return EvidenceItem.model_validate(resp.json())

    def get_stats(self) -> CoverageStats:
        resp = self._client.get("/v1/evidence/stats")
        resp.raise_for_status()
        return CoverageStats.model_validate(resp.json())


class AsyncLawUSAClient:
    """Asynchronous HTTP SDK for AI agents connecting to the law-in-usa FastAPI service."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        *,
        timeout: float = 15.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=self._base_url, timeout=timeout
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> AsyncLawUSAClient:
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.aclose()

    async def health(self) -> dict[str, Any]:
        resp = await self._client.get("/health")
        resp.raise_for_status()
        return dict(resp.json())

    async def search(self, query: EvidenceQuery) -> EvidenceSearchResponse:
        resp = await self._client.post(
            "/v1/evidence/search",
            json=query.model_dump(mode="json", exclude_none=True),
        )
        resp.raise_for_status()
        return EvidenceSearchResponse.model_validate(resp.json())

    async def pack_evidence(self, request: EvidencePackRequest) -> EvidencePack:
        resp = await self._client.post(
            "/v1/evidence/pack",
            json=request.model_dump(mode="json", exclude_none=True),
        )
        resp.raise_for_status()
        return EvidencePack.model_validate(resp.json())

    async def lookup_citation(
        self,
        citation: str,
        *,
        jurisdiction: str | None = None,
        limit: int = 10,
        include_full_text: bool = False,
    ) -> list[EvidenceItem]:
        params: dict[str, Any] = {
            "limit": limit,
            "include_full_text": include_full_text,
        }
        if jurisdiction:
            params["jurisdiction"] = jurisdiction
        resp = await self._client.get(
            f"/v1/evidence/citation/{quote(citation, safe='')}",
            params=params,
        )
        resp.raise_for_status()
        payload = resp.json()
        return [EvidenceItem.model_validate(item) for item in payload.get("items", [])]

    async def get_document(self, document_id: int) -> EvidenceItem | None:
        resp = await self._client.get(f"/v1/evidence/documents/{int(document_id)}")
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return EvidenceItem.model_validate(resp.json())

    async def get_stats(self) -> CoverageStats:
        resp = await self._client.get("/v1/evidence/stats")
        resp.raise_for_status()
        return CoverageStats.model_validate(resp.json())
