"""Local Model Context Protocol (MCP) stdio server providing mock maritime port weather.

How the MCP flow works when `WEATHER_PROVIDER=mcp`:
    LangGraph Orchestrator -> WeatherTool -> MCP stdio ClientSession
        -> spawns `python -m routewise.mcp_servers.weather_mcp_server`
        -> JSON-RPC `tools/call` ("get_port_weather") -> returns structured port forecast.

This demonstrates real MCP tool decoupling locally without paid APIs or cloud services.
Data returned is clearly labelled as MOCK sample weather data.
"""

from __future__ import annotations

import json

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("routewise-weather-mcp")

MOCK_PORT_WEATHER: dict[str, dict] = {
    "rotterdam": {
        "location": "Rotterdam (North Sea Corridor)",
        "condition": "Winter Gale Warning",
        "wind_knots": 44,
        "wave_height_m": 5.4,
        "temperature_c": 4,
        "risk_level": "HIGH",
        "advisory": "Gale-force gusts >40 knots and 5.4m waves forecast; potential 18-36h berthing delays and hazmat lashing check advised.",
    },
    "shanghai": {
        "location": "Shanghai (Yangshan Deep-Water Port)",
        "condition": "Patchy Coastal Fog",
        "wind_knots": 16,
        "wave_height_m": 1.4,
        "temperature_c": 11,
        "risk_level": "MODERATE",
        "advisory": "Intermittent morning visibility restrictions causing minor pilotage queues (4-8h).",
    },
    "los angeles": {
        "location": "Los Angeles / Long Beach",
        "condition": "Clear / Light Swell",
        "wind_knots": 12,
        "wave_height_m": 1.1,
        "temperature_c": 18,
        "risk_level": "LOW",
        "advisory": "Favorable port weather conditions; no weather-related terminal closures expected.",
    },
    "long beach": {
        "location": "Long Beach",
        "condition": "Clear / Light Swell",
        "wind_knots": 11,
        "wave_height_m": 1.0,
        "temperature_c": 18,
        "risk_level": "LOW",
        "advisory": "Normal marine operating conditions.",
    },
    "hamburg": {
        "location": "Hamburg (Elbe Estuary)",
        "condition": "High Winds & Freezing Rain",
        "wind_knots": 34,
        "wave_height_m": 3.2,
        "temperature_c": 1,
        "risk_level": "MODERATE",
        "advisory": "Elevated Elbe estuary gusts; monitor crane wind cutoffs and cold-chain reefer power checks.",
    },
    "singapore": {
        "location": "Singapore Strait",
        "condition": "Passing Tropical Squalls",
        "wind_knots": 22,
        "wave_height_m": 1.6,
        "temperature_c": 29,
        "risk_level": "LOW",
        "advisory": "Brief afternoon squalls; normal transshipment throughput.",
    },
    "new york": {
        "location": "Port of New York / New Jersey",
        "condition": "Brisk Northerly Winds",
        "wind_knots": 28,
        "wave_height_m": 2.4,
        "temperature_c": 3,
        "risk_level": "MODERATE",
        "advisory": "Cold front passing; minor tug scheduling delays possible.",
    },
    "antwerp": {
        "location": "Antwerp (Scheldt Estuary)",
        "condition": "Gusty Rain Showers",
        "wind_knots": 32,
        "wave_height_m": 2.8,
        "temperature_c": 5,
        "risk_level": "MODERATE",
        "advisory": "North Sea storm fringe bringing gusty conditions along the Scheldt.",
    },
    "mumbai": {
        "location": "Mumbai (Nhava Sheva / JNPT)",
        "condition": "Clear / Dry",
        "wind_knots": 10,
        "wave_height_m": 0.9,
        "temperature_c": 28,
        "risk_level": "LOW",
        "advisory": "Calm Arabian Sea departure conditions.",
    },
    "shenzhen": {
        "location": "Shenzhen (Yantian Port)",
        "condition": "Partly Cloudy",
        "wind_knots": 14,
        "wave_height_m": 1.1,
        "temperature_c": 20,
        "risk_level": "LOW",
        "advisory": "Normal operations.",
    },
}


def lookup_mock_port_weather(location: str) -> dict:
    key = (location or "").strip().lower()
    for port_key, data in MOCK_PORT_WEATHER.items():
        if port_key in key or key in port_key:
            return {
                **data,
                "source": "MCP_MOCK_WEATHER_SERVER",
                "is_mock": True,
                "notice": "[MOCK DATA] Sample port weather forecast for prototype demonstration only.",
            }
    return {
        "location": location or "Unknown Port",
        "condition": "Moderate Marine Conditions (Mock Fallback)",
        "wind_knots": 18,
        "wave_height_m": 1.8,
        "temperature_c": 15,
        "risk_level": "LOW",
        "advisory": "No severe weather alert in local mock dataset for this location.",
        "source": "MCP_MOCK_WEATHER_SERVER",
        "is_mock": True,
        "notice": "[MOCK DATA] Sample fallback weather forecast for prototype demonstration only.",
    }


@mcp.tool()
def get_port_weather(location: str) -> str:
    """Return clearly labelled mock maritime weather conditions for a port or sea corridor."""
    return json.dumps(lookup_mock_port_weather(location))


if __name__ == "__main__":
    mcp.run(transport="stdio")
