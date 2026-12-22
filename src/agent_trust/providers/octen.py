"""Octen (octen.ai) — one vendor, three endpoints, two categories.

Octen sells Web Search, Web Search Premier and Extract off one key, so all
three adapters live here. Registry names must be globally unique, hence
`octen` and `octen-premier` (web-search) and `octen-extract` (scraping).

`octen` and `octen-extract` are listed in their categories (2026-12-22).
`octen-premier` is registered and listed nowhere: one row per provider per
category, and `/search` is the endpoint Octen names as an agent's default.

Written 2026-12-21 from the published API reference and trialled the same
day from a laptop into a scratch db: 50/50 ok on each search endpoint, 16/16
on extract, every response in the documented shape. What that trial could
not settle is marked "not measured" below.
"""

from __future__ import annotations

from typing import Any

import httpx

from agent_trust.harness.models import Document, ProviderResponse, SearchResult, Task
from agent_trust.providers.base import ProviderAdapter

SEARCH_URL = "https://api.octen.ai/search"
PREMIER_URL = "https://api.octen.ai/search-premier"
EXTRACT_URL = "https://api.octen.ai/extract"
ENV_VAR = "OCTEN_API_KEY"


def _raise_on_error_code(provider: str, body: Any) -> None:
    """Octen puts its own status in the body: `code` 0 is success, anything
    else an error with a `msg`. The reference lists errors under 4xx/5xx,
    which `raise_for_status` already catches; it does not say an error can
    never arrive as HTTP 200, so a non-zero `code` is checked as well — an
    error body parsed as a result would be an empty answer the judge scores,
    not the provider failure it is."""
    code = body.get("code") if isinstance(body, dict) else None
    if code not in (0, None):
        raise RuntimeError(f"{provider} returned code {code}: {body.get('msg')}")


class OctenSearchAdapter(ProviderAdapter):
    """Octen Web Search (`/search`) at the API's defaults, ten results.

    `count` is the one parameter set: the API returns 5 when it is omitted and
    every other web-search adapter here asks for 10. Everything else is what
    an agent gets by sending only a query — `result_type: standard`,
    highlights on at up to 512 tokens per result (the snippet), `safesearch:
    strict`. `full_content` stays off: no other web-search adapter here pulls
    whole pages. No `language` is forwarded, as in every other adapter.
    """

    name = "octen"
    endpoint = SEARCH_URL
    cost_per_unit_usd = 0.001  # $1.00 / 1K calls
    pricing_ref = "https://octen.ai/pricing, verified 2026-12-22 — Web Search $1.00/1K calls pay-as-you-go, full content not requested"
    params = {"count": 10}
    # Octen limits Web Search to 20 requests/second on a pay-as-you-go
    # account with balance, counted in fixed one-second windows (docs:
    # resources/rate-limits; the counting confirmed by Octen in writing,
    # 2026-12-22). Its own processing time in the trial was 100-286 ms a
    # call (`meta.latency`, median 142), so the runner's eight at once can
    # start 40 or more in a second from a host near its edge. The laptop
    # trial did not show it: about 380 ms of network per call held the
    # burst to 17 starts a second, no 429. (However the fixed windows fall,
    # one of them held at least 14 of those starts, so the account is on
    # the 20 limit and not a new account's 10.) Two in flight cannot pass 20 a
    # second unless calls return in under 100 ms, the fastest Octen
    # reported, and is still twice the one call an agent makes at selection
    # time. Not measured: this cap from the benchmark host.
    max_concurrency = 2

    def __init__(self) -> None:
        self._api_key = self.require_env(self.name, ENV_VAR)

    def config(self) -> dict:
        return {**super().config(), "endpoint": self.endpoint, "params": dict(self.params)}

    async def run_task(self, task: Task, *, timeout_s: float) -> ProviderResponse:
        payload = {"query": task.input["query"], **self.params}
        request = {"method": "POST", "url": self.endpoint, "json": payload}
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.post(
                self.endpoint, json=payload, headers={"x-api-key": self._api_key}
            )
            resp.raise_for_status()
            body = resp.json()

        _raise_on_error_code(self.name, body)
        results = [
            SearchResult(
                title=r.get("title") or "",
                url=r.get("url") or "",
                # `highlight` is one string of query-relevant excerpts;
                # `full_content` is absent unless it was asked for
                snippet=r.get("highlight") or "",
            )
            for r in (body.get("data") or {}).get("results") or []
        ]
        return ProviderResponse(request=request, raw_response=body, results=results)


class OctenPremierAdapter(OctenSearchAdapter):
    """Octen Web Search Premier (`/search-premier`): the same request and
    response schema as `/search`, described as deeper retrieval and
    reranking, at its own price. Same configuration as `octen`, so the only
    difference between the two is the endpoint.

    In no category. Every other web-search provider has one row, and Octen
    names `/search` as the one for an agent grounding answers. It also
    cannot be measured cleanly yet: see the cap below.
    """

    name = "octen-premier"
    endpoint = PREMIER_URL
    cost_per_unit_usd = 0.00375  # $3.75 / 1K calls
    pricing_ref = "https://octen.ai/pricing, read 2026-12-21 — Web Search Premier $3.75/1K calls pay-as-you-go, full content not requested"
    # Premier has its own documented limit of 2 QPS, which no plan raises
    # (docs: resources/rate-limits, read 2026-12-21). The runner's global
    # limit starts eight calls at once, so a cap is needed by arithmetic, and
    # one in flight is the tightest the runner can declare. In the trial that
    # was 1.3 calls a second (fastest call 625 ms from a laptop), at most two
    # starts in any second, no 429. It is not enough from the benchmark
    # host: Octen's own processing time was 258 ms at its fastest, so one
    # call at a time can start three or four in a second. Octen's advice
    # (2026-12-22) is one start every 0.75 s, and the runner can cap
    # concurrency but cannot pace starts. Listing this adapter needs that
    # first.
    max_concurrency = 1


class OctenExtractAdapter(ProviderAdapter):
    """Octen Extract, markdown out, `mode: standard`, fresh fetch.

    `standard` is the API default and the $1/1k tier. `advanced` ($2.50/1k)
    is for hard-to-reach pages, which the suite excludes by policy; `auto`
    picks per URL and bills by the mode it resolved to, so one configuration
    would carry two prices. `format: markdown` is also the default, sent so
    the snapshot states it.

    `max_age_seconds: 300` is the one departure from the defaults. Octen
    serves a cached copy younger than this value, 24 hours when omitted. The
    suite asks for the same URLs about every 24 hours, so on the default a
    call would be a cache hit or a live fetch depending on when the run
    started — two different latencies behind one number. 300 is the documented
    minimum and makes every nightly call a live fetch, the condition firecrawl
    runs under (`maxAge: 0`) as nearly as Octen allows: the cache is shared
    between all accounts (confirmed by Octen in writing, 2026-12-22), so a
    call can be served a copy another customer fetched in the previous five
    minutes, never an older one. Each raw response carries
    `time_last_crawled`, which shows what a given call was served. In the
    trial all 16 carried a crawl time inside the call itself, i.e. live
    fetches.

    The per-URL `timeout` keeps its default (30 s): no scraping adapter here
    overrides a provider-side timeout. One URL per call, though the endpoint
    takes up to 20: one task is one call everywhere in the harness.
    """

    name = "octen-extract"
    cost_per_unit_usd = 0.001  # $1.00 / 1K URLs, standard mode
    pricing_ref = "https://octen.ai/pricing, verified 2026-12-22 — Extract $1.00/1K URLs in standard mode (advanced $2.50/1K, not used), failed URLs not billed"
    params = {"mode": "standard", "format": "markdown", "max_age_seconds": 300}

    def __init__(self) -> None:
        self._api_key = self.require_env(self.name, ENV_VAR)

    def config(self) -> dict:
        return {**super().config(), "endpoint": EXTRACT_URL, "params": dict(self.params)}

    async def run_task(self, task: Task, *, timeout_s: float) -> ProviderResponse:
        url = task.input["url"]
        payload = {"urls": [url], **self.params}
        request = {"method": "POST", "url": EXTRACT_URL, "json": payload}
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.post(
                EXTRACT_URL, json=payload, headers={"x-api-key": self._api_key}
            )
            resp.raise_for_status()
            body = resp.json()

        _raise_on_error_code(self.name, body)
        items = (body.get("data") or {}).get("results") or []
        if not items:
            raise RuntimeError("octen extract returned no result for the URL")
        item = items[0]
        # a batch answers HTTP 200 with code 0 even when the item failed —
        # a provider failure, not an empty page
        if item.get("status") == "failed":
            raise RuntimeError(f"octen extract failed: {item.get('error_message')}")
        document = Document(
            url=item.get("url") or url,
            content=item.get("full_content") or "",
            title=item.get("title") or "",
            # the response carries no HTTP status for the target page
        )
        return ProviderResponse(request=request, raw_response=body, results=[document])
