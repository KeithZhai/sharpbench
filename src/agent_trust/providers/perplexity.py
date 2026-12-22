from __future__ import annotations

import httpx

from agent_trust.harness.models import ProviderResponse, SearchResult, Task
from agent_trust.providers.base import ProviderAdapter

API_URL = "https://api.perplexity.ai/chat/completions"


class PerplexityAdapter(ProviderAdapter):
    """Perplexity Sonar returns a synthesized answer plus source results.

    The answer is normalized as the first result (empty url) so the judge can
    credit it; the cited sources follow as ordinary results. Cost is an
    approximation: Sonar bills per request plus per token, so one flat
    per-call figure stands in for both. Since 2026-12-21 that figure is
    measured, not read off a page: Perplexity's pricing page no longer lists
    Sonar, and each response reports what the call was billed
    (`usage.cost.total_cost`). The request fee in that field was $0.005
    through 2026-09-29 and $0.0025 by 2026-11-18 (the 10-15 batch has both);
    the 0.006 stored until 2026-12-21 described the earlier fee.
    """

    name = "perplexity"
    cost_per_unit_usd = 0.0038  # $0.0025 request fee + tokens, as billed on this suite
    pricing_ref = "measured 2026-12-21, approximate — mean usage.cost.total_cost over 299 ok calls in six nightly batches, 2026-12-15 to 12-21, was $0.00384 ($0.0025 request fee at low search context, plus tokens); https://docs.perplexity.ai/getting-started/pricing no longer lists Sonar"
    # Perplexity enforces its per-minute tier quota in ~1-second slices
    # (measured 2026-08-12 on Tier 1: x-ratelimit-limit 3 on a 1s window), so
    # the runner's full-batch burst trips it even far under the documented
    # 150 RPM. Two in flight at Sonar's ~2s generation latency stays under
    # 1 req/s steady — an agent-representative load, not a stress test.
    max_concurrency = 2

    def __init__(self) -> None:
        self._api_key = self.require_env(self.name, "PERPLEXITY_API_KEY")

    def config(self) -> dict:
        return {**super().config(), "endpoint": API_URL, "params": {"model": "sonar"}}

    async def run_task(self, task: Task, *, timeout_s: float) -> ProviderResponse:
        payload = {
            "model": "sonar",
            "messages": [{"role": "user", "content": task.input["query"]}],
        }
        request = {"method": "POST", "url": API_URL, "json": payload}
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.post(
                API_URL,
                json=payload,
                headers={"Authorization": f"Bearer {self._api_key}"},
            )
            resp.raise_for_status()
            body = resp.json()

        results = []
        answer = (body.get("choices") or [{}])[0].get("message", {}).get("content")
        if answer:
            results.append(
                SearchResult(title="Synthesized answer (sonar)", url="", snippet=answer)
            )
        for r in body.get("search_results") or []:
            results.append(
                SearchResult(
                    title=r.get("title") or "",
                    url=r.get("url", ""),
                    snippet=r.get("snippet") or "",
                )
            )
        # older response shape: bare citation URLs
        if len(results) <= 1:
            for url in body.get("citations") or []:
                results.append(SearchResult(title="", url=url, snippet=""))
        return ProviderResponse(request=request, raw_response=body, results=results)
