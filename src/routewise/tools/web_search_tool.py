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
        "title": "[MOCK WEB ADVISORY] North Sea & Rotterdam Reefer Terminal Winter Gale Bulletin",
        "url": "https://example.invalid/mock-maritime-news/rotterdam-dairy-reefer-2026",
        "snippet": (
            "Fictional advisory: Port of Rotterdam reefer terminals report 24-hour berthing "
            "congestion due to North Sea winter gales; carriers advise checking chilled milk "
            "and cheese reefer power cables and pre-arrival veterinary documentation."
        ),
        "keywords": "rotterdam north sea storm wind congestion reefer milk cheese dairy delay",
    },
    {
        "title": "[MOCK WEB ADVISORY] Mediterranean to Northern Europe Reefer Congestion & Hamburg Delays",
        "url": "https://example.invalid/mock-maritime-news/hamburg-reefer-congestion-2026",
        "snippet": (
            "Fictional advisory: Vessels sailing from Piraeus and Genoa to Hamburg and Antwerp "
            "face 3 to 5 day reefer plug queues due to Elbe estuary wind restrictions, raising "
            "shelf-life and compressor failure risks for chilled yoghurt and dairy cargoes."
        ),
        "keywords": "hamburg piraeus elbe congestion yoghurt yogurt reefer delay disruption compressor shelf life",
    },
    {
        "title": "[MOCK WEB ADVISORY] US East Coast Dairy Import & Reefer Shore-Power Notice",
        "url": "https://example.invalid/mock-maritime-news/new-york-dairy-reefer-2026",
        "snippet": (
            "Fictional advisory: Port of New York / New Jersey reefer yards report elevated "
            "inspection queues on chilled European cheese consignments missing veterinary "
            "certificate seal numbers; verify shore-power plugs during holds."
        ),
        "keywords": "new york cheese gouda veterinary customs hold shore power reefer dairy news",
    },
    {
        "title": "[MOCK WEB ADVISORY] Red Sea & Cape of Good Hope Cold-Chain Transit Time Update",
        "url": "https://example.invalid/mock-maritime-news/red-sea-dairy-cold-chain-2026",
        "snippet": (
            "Fictional advisory: Long-haul Oceania-to-Europe and Europe-to-Asia dairy reefer "
            "sailings rerouted around the Cape of Good Hope face 8 to 11 extra transit days, "
            "requiring continuous digital thermograph monitoring for butter and milk containers."
        ),
        "keywords": "red sea suez cape good hope reroute auckland cork singapore butter milk transit advisory",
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
            "notice": "[MOCK DATA] Sample maritime web advisories for demonstration and testing only.",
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
