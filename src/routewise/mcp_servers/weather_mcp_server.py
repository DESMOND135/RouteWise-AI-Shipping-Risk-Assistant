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
        "advisory": "Fictional advisory: Gale-force gusts >40 knots and 5.4m waves forecast; potential 18-36h berthing delays and deck reefer power-cable check advised for chilled dairy cargo.",
    },
    "auckland": {
        "location": "Auckland (Waitemata Dairy Export Terminal)",
        "condition": "Partly Cloudy / Moderate Swell",
        "wind_knots": 15,
        "wave_height_m": 1.3,
        "temperature_c": 19,
        "risk_level": "LOW",
        "advisory": "Fictional advisory: Normal reefer loading and shore-power operations.",
    },
    "piraeus": {
        "location": "Piraeus (Aegean Reefer Berth)",
        "condition": "Breezy / Clear",
        "wind_knots": 18,
        "wave_height_m": 1.5,
        "temperature_c": 16,
        "risk_level": "LOW",
        "advisory": "Fictional advisory: Stable Mediterranean departure weather; verify chilled yoghurt reefer set-point prior to gate-in.",
    },
    "cork": {
        "location": "Port of Cork (Ringaskiddy Terminal)",
        "condition": "Light Rain & Swell",
        "wind_knots": 21,
        "wave_height_m": 2.0,
        "temperature_c": 8,
        "risk_level": "LOW",
        "advisory": "Fictional advisory: Normal frozen butter reefer loading conditions.",
    },
    "genoa": {
        "location": "Port of Genoa (Ligurian Sea)",
        "condition": "Mild / Light Wind",
        "wind_knots": 13,
        "wave_height_m": 1.0,
        "temperature_c": 14,
        "risk_level": "LOW",
        "advisory": "Fictional advisory: Smooth departure conditions for chilled cheese reefers.",
    },
    "los angeles": {
        "location": "Los Angeles / Long Beach",
        "condition": "Clear / Light Swell",
        "wind_knots": 12,
        "wave_height_m": 1.1,
        "temperature_c": 18,
        "risk_level": "LOW",
        "advisory": "Fictional advisory: Favorable port weather conditions; no weather-related reefer terminal closures expected.",
    },
    "long beach": {
        "location": "Long Beach",
        "condition": "Clear / Light Swell",
        "wind_knots": 11,
        "wave_height_m": 1.0,
        "temperature_c": 18,
        "risk_level": "LOW",
        "advisory": "Fictional advisory: Normal marine operating conditions.",
    },
    "hamburg": {
        "location": "Hamburg (Elbe Estuary)",
        "condition": "High Winds & Freezing Rain",
        "wind_knots": 34,
        "wave_height_m": 3.2,
        "temperature_c": 1,
        "risk_level": "MODERATE",
        "advisory": "Fictional advisory: Elevated Elbe estuary gusts; monitor crane wind cutoffs and cold-chain reefer shore-power stability.",
    },
    "singapore": {
        "location": "Singapore Strait",
        "condition": "Passing Tropical Squalls",
        "wind_knots": 22,
        "wave_height_m": 1.6,
        "temperature_c": 29,
        "risk_level": "LOW",
        "advisory": "Fictional advisory: High ambient tropical heat (29C); keep frozen dairy reefers plugged into continuous terminal shore power.",
    },
    "new york": {
        "location": "Port of New York / New Jersey",
        "condition": "Brisk Northerly Winds",
        "wind_knots": 28,
        "wave_height_m": 2.4,
        "temperature_c": 3,
        "risk_level": "MODERATE",
        "advisory": "Fictional advisory: Cold front passing; minor tug scheduling delays possible, verify shore power for held dairy reefers.",
    },
    "antwerp": {
        "location": "Antwerp (Scheldt Estuary)",
        "condition": "Gusty Rain Showers",
        "wind_knots": 32,
        "wave_height_m": 2.8,
        "temperature_c": 5,
        "risk_level": "MODERATE",
        "advisory": "Fictional advisory: North Sea storm fringe bringing gusty conditions along the Scheldt; monitor reefer yard congestion.",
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
                "notice": "[MOCK DATA] Sample port weather forecast for demonstration and testing only.",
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
        "notice": "[MOCK DATA] Sample fallback weather forecast for demonstration and testing only.",
    }


@mcp.tool()
def get_port_weather(location: str) -> str:
    """Return clearly labelled mock maritime weather conditions for a port or sea corridor."""
    return json.dumps(lookup_mock_port_weather(location))


if __name__ == "__main__":
    mcp.run(transport="stdio")
