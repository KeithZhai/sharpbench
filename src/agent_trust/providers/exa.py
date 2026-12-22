from __future__ import annotations

import httpx

from agent_trust.harness.models import ProviderResponse, SearchResult, Task
from agent_trust.providers.base import ProviderAdapter

API_URL = "https://api.exa.ai/search"


class ExaAdapter(ProviderAdapter):
    name = "exa"
    # $7/1k per search, and that price covers up to 10 results with their
    # highlights. The $1/1k-pages content rate belongs to the separate
    # /contents endpoint. From 2026-08-05 to 2026-12-21 this read 0.017: that
    # snapshot added the /contents rate for 10 pages on top of the search, and
    # overstated the price 2.4x. Exa reports what it bills in each response
    # (`costDollars.total`): all 650 archived calls checked, from 13 nights
    # between 2026-08-06 and 2026-12-21, read 0.007. PROJECT.md decisions log,
    # 2026-12-21.
    cost_per_unit_usd = 0.007
    pricing_ref = "https://exa.ai/pricing, verified 2026-12-21 — $7/1k requests for auto search, up to 10 results, highlights included; matches the costDollars.total Exa returns with each response"

    def __init__(self) -> None:
        self._api_key = self.require_env(self.name, "EXA_API_KEY")

    def config(self) -> dict:
        return {
            **super().config(),
            "endpoint": API_URL,
            "params": {"numResults": 10, "contents": {"highlights": True}},
        }

    async def run_task(self, task: Task, *, timeout_s: float) -> ProviderResponse:
        payload = {
            "query": task.input["query"],
            "numResults": 10,
            "contents": {"highlights": True},
        }
        request = {"method": "POST", "url": API_URL, "json": payload}
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.post(
                API_URL,
                json=payload,
                headers={"x-api-key": self._api_key, "Content-Type": "application/json"},
            )
            resp.raise_for_status()
            body = resp.json()

        results = [
            SearchResult(
                title=r.get("title") or "",
                url=r.get("url", ""),
                snippet=" … ".join(r.get("highlights") or []),
            )
            for r in body.get("results", [])
        ]
        return ProviderResponse(request=request, raw_response=body, results=results)
