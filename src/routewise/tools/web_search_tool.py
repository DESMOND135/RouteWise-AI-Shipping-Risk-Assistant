"""Web Search tool supporting local Mock maritime advisories (default) and optional Tavily API.

Default mode (`WEB_SEARCH_PROVIDER=mock`) incurs zero paid API calls and clearly
labels every result with `[MOCK WEB ADVISORY]`.
"""

from __future__ import annotations

from typing import Any

import httpx

from routewise.config import Settings

MOCK_MARITIME_NEWS: list[dict[str, str]] = [
    {
        "title": "[MOCK WEB ADVISORY] North Sea & Rotterdam Terminal Winter Weather Bulletin",
        "url": "https://example.invalid/mock-maritime-news/rotterdam-winter-2026",
        "snippet": (
            "Fictional advisory: Port of Rotterdam container terminals report 24-hour "
            "berthing congestion due to North Sea winter gales; carriers advise checking "
            "Class 9 hazmat container lashing and ICS2 pre-arrival clearance."
        ),
        "keywords": "rotterdam north sea storm wind congestion port strike delay",
    },
    {
        "title": "[MOCK WEB ADVISORY] Red Sea & Cape of Good Hope Transit Time Update",
        "url": "https://example.invalid/mock-maritime-news/red-sea-cape-rerouting-2026",
        "snippet": (
            "Fictional advisory: Major Asia-Europe container lines continue routing via the "
            "Cape of Good Hope, adding 8 to 11 transit days for Mumbai-Hamburg and "
            "Shanghai-Rotterdam sailings and raising cold-chain reefer monitoring requirements."
        ),
        "keywords": "red sea suez cape good hope reroute hamburg mumbai delay asia europe disruption",
    },
    {
        "title": "[MOCK WEB ADVISORY] US West Coast Port & CBP ISF Enforcement Notice",
        "url": "https://example.invalid/mock-maritime-news/us-cbp-isf-2026",
        "snippet": (
            "Fictional advisory: US CBP at Los Angeles and Long Beach has stepped up "
            "automated audits on ISF 10+2 manufacturer addresses and dual-use electronics "
            "shipments originating from Shenzhen and East Asia."
        ),
        "keywords": "los angeles long beach cbp isf tariff strike shenzhen customs hold news",
    },
    {
        "title": "[MOCK WEB ADVISORY] Panama Canal Draft & Slot Allocation Outlook",
        "url": "https://example.invalid/mock-maritime-news/panama-canal-2026",
        "snippet": (
            "Fictional advisory: Gatun Lake water levels have stabilized; daily Neopanamax "
            "transit slots remain under reservation management with minimal queue times."
        ),
        "keywords": "panama canal draft drought new york east coast transit advisory",
    },
]


class WebSearchTool:
    name = "web_search_tool"
    description = (
        "Search recent maritime logistics advisories, port congestion alerts, canal "
        "disruptions, strikes, or tariff news."
    )

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.provider = settings.web_search_provider

    def _mock_search(self, query: str, max_results: int = 3) -> dict[str, Any]:
        q_tokens = set(query.lower().split())
        scored: list[tuple[int, dict[str, str]]] = []
        for item in MOCK_MARITIME_NEWS:
            bag = set((item["keywords"] + " " + item["title"] + " " + item["snippet"]).lower().split())
            overlap = len(q_tokens & bag)
            scored.append((overlap, item))
        scored.sort(key=lambda x: x[0], reverse=True)
        chosen = [item for score, item in scored if score > 0][:max_results]
        if not chosen:
            chosen = [MOCK_MARITIME_NEWS[0]]

        return {
            "provider": "mock",
            "is_mock": True,
            "notice": "[MOCK DATA] Sample maritime web advisories for prototype demonstration only.",
            "results": [
                {"title": c["title"], "url": c["url"], "snippet": c["snippet"]}
                for c in chosen
            ],
        }

    def _tavily_search(self, query: str, max_results: int = 3) -> dict[str, Any]:
        api_key = self.settings.tavily_api_key.strip()
        if not api_key or api_key.startswith("your_"):
            fallback = self._mock_search(query, max_results=max_results)
            fallback["notice"] = (
                "[MOCK FALLBACK] TAVILY_API_KEY not configured; returning mock maritime advisories."
            )
            return fallback

        with httpx.Client(timeout=self.settings.tool_timeout_seconds) as client:
            resp = client.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": api_key,
                    "query": query,
                    "max_results": max_results,
                    "search_depth": "basic",
                },
            )
            resp.raise_for_status()
            data = resp.json()

        return {
            "provider": "tavily",
            "is_mock": False,
            "results": [
                {
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "snippet": (r.get("content") or "")[:300],
                }
                for r in data.get("results", [])[:max_results]
            ],
        }

    def run(self, query: str, max_results: int = 3) -> dict[str, Any]:
        if self.provider == "tavily":
            return self._tavily_search(query=query, max_results=max_results)
        return self._mock_search(query=query, max_results=max_results)
