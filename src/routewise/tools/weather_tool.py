"""Weather tool supporting Mock (default), local MCP stdio server, Open-Meteo, and OpenWeatherMap.

Providers (configured via `WEATHER_PROVIDER`):
- `mock` (default): Zero network calls, clearly labelled `[MOCK DATA]` port forecasts.
- `mcp`: Calls the local stdio MCP server (`routewise.mcp_servers.weather_mcp_server`)
  using the official `mcp` Python SDK to demonstrate live MCP tool invocation.
- `open_meteo` (optional): Free Open-Meteo REST API (no API key needed; requires internet).
- `openweathermap` (optional): Requires `OPENWEATHER_API_KEY`.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import Any

import httpx

from routewise.config import PROJECT_ROOT, Settings
from routewise.mcp_servers.weather_mcp_server import lookup_mock_port_weather
from routewise.observability.logging_config import get_logger

logger = get_logger("routewise.tools.weather_tool")

_PORT_COORDS: dict[str, tuple[float, float]] = {
    "rotterdam": (51.9244, 4.4777),
    "auckland": (-36.8485, 174.7633),
    "piraeus": (37.9420, 23.6462),
    "cork": (51.8985, -8.4756),
    "genoa": (44.4056, 8.9463),
    "los angeles": (33.7405, -118.2719),
    "long beach": (33.7542, -118.2165),
    "hamburg": (53.5511, 9.9937),
    "singapore": (1.2644, 103.8220),
    "new york": (40.6681, -74.0451),
    "antwerp": (51.2602, 4.4028),
}


class WeatherTool:
    name = "weather_tool"
    description = (
        "Fetch marine/port weather conditions and storm risk advisories for a destination "
        "or origin port (e.g. Rotterdam, Shanghai, Hamburg, Los Angeles, Singapore)."
    )

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.provider = settings.weather_provider

    async def _call_mcp_weather(self, location: str) -> dict[str, Any]:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        env = dict(os.environ)
        src_path = str(PROJECT_ROOT / "src")
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing_pp}" if existing_pp else src_path

        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "routewise.mcp_servers.weather_mcp_server"],
            env=env,
        )
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool("get_port_weather", {"location": location})
                text_parts = [
                    getattr(item, "text", str(item)) for item in (result.content or [])
                ]
                raw = "\n".join(text_parts).strip()
                parsed = json.loads(raw)
                parsed["transport"] = "mcp_stdio"
                return parsed

    def _call_open_meteo(self, location: str) -> dict[str, Any]:
        key = location.strip().lower()
        coords = next((v for k, v in _PORT_COORDS.items() if k in key), None)
        if not coords:
            return lookup_mock_port_weather(location)
        lat, lon = coords
        url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            "&current=temperature_2m,wind_speed_10m"
        )
        with httpx.Client(timeout=self.settings.tool_timeout_seconds) as client:
            resp = client.get(url)
            resp.raise_for_status()
            cur = resp.json().get("current", {})
        wind_kmh = float(cur.get("wind_speed_10m", 0.0))
        wind_knots = round(wind_kmh * 0.539957, 1)
        risk = "HIGH" if wind_knots >= 40 else ("MODERATE" if wind_knots >= 25 else "LOW")
        return {
            "location": location,
            "condition": "Live Open-Meteo Observation",
            "wind_knots": wind_knots,
            "wave_height_m": None,
            "temperature_c": cur.get("temperature_2m"),
            "risk_level": risk,
            "advisory": f"Live wind speed {wind_knots} knots from Open-Meteo.",
            "source": "OPEN_METEO_LIVE",
            "is_mock": False,
        }

    def _call_openweathermap(self, location: str) -> dict[str, Any]:
        api_key = self.settings.openweather_api_key.strip()
        if not api_key or api_key.startswith("your_"):
            data = lookup_mock_port_weather(location)
            data["notice"] = (
                "[MOCK FALLBACK] OPENWEATHER_API_KEY not configured; returning mock port weather."
            )
            return data
        url = "https://api.openweathermap.org/data/2.5/weather"
        with httpx.Client(timeout=self.settings.tool_timeout_seconds) as client:
            resp = client.get(url, params={"q": location, "appid": api_key, "units": "metric"})
            resp.raise_for_status()
            body = resp.json()
        wind_ms = float(body.get("wind", {}).get("speed", 0.0))
        wind_knots = round(wind_ms * 1.94384, 1)
        risk = "HIGH" if wind_knots >= 40 else ("MODERATE" if wind_knots >= 25 else "LOW")
        return {
            "location": body.get("name", location),
            "condition": body.get("weather", [{}])[0].get("description", "unknown"),
            "wind_knots": wind_knots,
            "wave_height_m": None,
            "temperature_c": body.get("main", {}).get("temp"),
            "risk_level": risk,
            "advisory": f"Live OpenWeatherMap wind speed {wind_knots} knots.",
            "source": "OPENWEATHERMAP_LIVE",
            "is_mock": False,
        }

    def run(self, location: str) -> dict[str, Any]:
        if self.provider == "mcp":
            try:
                return asyncio.run(
                    asyncio.wait_for(
                        self._call_mcp_weather(location),
                        timeout=self.settings.tool_timeout_seconds,
                    )
                )
            except Exception as exc:
                logger.warning("MCP weather call failed (%s); falling back to mock.", exc)
                fallback = lookup_mock_port_weather(location)
                fallback["mcp_fallback_reason"] = type(exc).__name__
                return fallback

        if self.provider == "open_meteo":
            return self._call_open_meteo(location)

        if self.provider == "openweathermap":
            return self._call_openweathermap(location)

        # Default: local mock weather (clearly labelled)
        data = lookup_mock_port_weather(location)
        data["source"] = "LOCAL_MOCK_WEATHER"
        return data
