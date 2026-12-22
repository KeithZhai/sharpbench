from __future__ import annotations

import httpx

from agent_trust.harness.models import Document, ProviderResponse, Task
from agent_trust.providers.base import ProviderAdapter

API_BASE = "https://r.jina.ai/"


class JinaAdapter(ProviderAdapter):
    """Jina Reader: prefix a URL with r.jina.ai and get clean markdown back.

    Billed per output token rather than per page, so there is no published
    per-call rate and the per-call figure depends on the pages. It is this
    suite's own: each response reports its tokens (`data.usage.tokens`), and
    the 16 pages averaged between 47,700 and 49,200 per call on each of the
    twelve nights checked from 2026-08-20 to 2026-12-21 (median about 24,000;
    the largest page returns about 227,000). Until 2026-12-21 this assumed a
    5-10k-token article at $0.02/M and read 0.0002, which understated what
    the suite is billed about 12x. Flagged approximate in `pricing_ref` the
    same way perplexity's is.
    """

    name = "jina"
    cost_per_unit_usd = 0.0024  # $0.050/M output tokens x ~48,700 tokens per call on this suite
    pricing_ref = "https://jina.ai/api-dashboard/pricing/, verified 2026-12-21 — approximate: $0.050/M output tokens (1B tokens for $50) x the ~48,700 tokens per call this suite's pages returned in six nightly batches, 2026-12-15 to 12-21"

    def __init__(self) -> None:
        self._api_key = self.require_env(self.name, "JINA_API_KEY")

    def config(self) -> dict:
        return {**super().config(), "endpoint": API_BASE, "params": {"accept": "application/json"}}

    async def run_task(self, task: Task, *, timeout_s: float) -> ProviderResponse:
        url = task.input["url"]
        target = f"{API_BASE}{url}"
        request = {"method": "GET", "url": target}
        async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=True) as client:
            resp = await client.get(
                target,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Accept": "application/json",
                },
            )
            resp.raise_for_status()
            body = resp.json()

        data = body.get("data") or {}
        document = Document(
            url=data.get("url") or url,
            content=data.get("content") or "",
            title=data.get("title") or "",
            status_code=body.get("status"),
        )
        return ProviderResponse(request=request, raw_response=body, results=[document])
