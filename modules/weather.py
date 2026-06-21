"""
Weather context module — fetches current conditions and 3-day forecast.

Data source: Open-Meteo forecast API (free, no API key).
Results are cached in the weather_cache table (DB) for 6 hours to avoid
hammering the API on every analyse request from the same location.

Flow: get_context() → resolve location → check cache → fetch API → cache → build context
"""

import json
from datetime import datetime, timezone

import httpx

from core.geocode import resolve
from db.conn import get_db
from .base import BaseModule, ModuleContext

_CACHE_TTL_HOURS = 6

# Open-Meteo WMO weather interpretation codes → human-readable description.
# Full list: https://open-meteo.com/en/docs#weathervariables
_WMO = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "depositing rime fog",
    51: "light drizzle", 53: "moderate drizzle", 55: "dense drizzle",
    61: "slight rain", 63: "moderate rain", 65: "heavy rain",
    71: "slight snow", 73: "moderate snow", 75: "heavy snow",
    80: "slight showers", 81: "moderate showers", 82: "violent showers",
    95: "thunderstorm", 96: "thunderstorm + hail", 99: "thunderstorm + heavy hail",
}


class WeatherModule(BaseModule):
    """
    Provides current weather and 3-day forecast as a ModuleContext.
    Table weather_cache is created by db.setup.init() at startup — no setup needed here.
    """
    name = "weather"

    def _get_cached(self, key: str) -> dict | None:
        """Return cached weather data for a location key if still within TTL, else None."""
        with get_db() as con:
            row = con.execute(
                "SELECT fetched_at, data_json FROM weather_cache WHERE location = ?", (key,)
            ).fetchone()
        if not row:
            return None
        age_h = (datetime.now(timezone.utc) - datetime.fromisoformat(row[0])).total_seconds() / 3600
        return json.loads(row[1]) if age_h < _CACHE_TTL_HOURS else None

    def _save_cache(self, key: str, data: dict) -> None:
        """Upsert weather data into the cache table with the current UTC timestamp."""
        with get_db() as con:
            con.execute(
                "INSERT OR REPLACE INTO weather_cache VALUES (?, ?, ?)",
                (key, datetime.now(timezone.utc).isoformat(), json.dumps(data)),
            )

    async def get_context(self, crop: str, location: str, date: str) -> ModuleContext:
        """
        Resolve the location, check cache, fetch from Open-Meteo if needed, return ModuleContext.
        Returns an unavailable context if location is empty or geocoding fails.
        """
        if not location:
            return ModuleContext(
                module_name=self.name, available=False,
                summary="Weather: no location provided",
                detail={"offline": True},
            )

        cached = self._get_cached(location)
        if cached:
            return self._build_context(cached)

        coords = await resolve(location)
        if not coords:
            return ModuleContext(
                module_name=self.name, available=False,
                summary=f"Weather: could not resolve '{location}'",
                detail={"offline": True},
            )

        lat, lon, name = coords
        try:
            async with httpx.AsyncClient(timeout=10) as c:
                r = await c.get(
                    "https://api.open-meteo.com/v1/forecast",
                    params={
                        "latitude":      lat,
                        "longitude":     lon,
                        "current":       "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,weather_code",
                        "forecast_days": 3,
                        "daily":         "precipitation_sum,temperature_2m_max,temperature_2m_min",
                    },
                )
                r.raise_for_status()
                data = r.json()
                data["_resolved_name"] = name
            self._save_cache(location, data)
            return self._build_context(data)
        except Exception:
            return ModuleContext(
                module_name=self.name, available=False,
                summary="Weather: network error (offline mode)",
                detail={"offline": True},
            )

    def _build_context(self, data: dict) -> ModuleContext:
        """Format raw Open-Meteo JSON into a ModuleContext summary and detail dict."""
        c    = data.get("current", {})
        name = data.get("_resolved_name", "unknown")
        temp = c.get("temperature_2m", "?")
        hum  = c.get("relative_humidity_2m", "?")
        rain = c.get("precipitation", 0)
        wind = c.get("wind_speed_10m", "?")
        code = c.get("weather_code", 0)
        desc = _WMO.get(code, f"code {code}")

        daily   = data.get("daily", {})
        rain_3d = sum(daily.get("precipitation_sum", [0, 0, 0])[:3])

        summary = (
            f"Weather at {name}: {desc}, {temp}°C, humidity {hum}%, "
            f"wind {wind} km/h, rain today {rain} mm, 3-day total {rain_3d:.1f} mm"
        )

        return ModuleContext(
            module_name=self.name,
            available=True,
            summary=summary,
            detail={
                "location":    name,
                "temperature": temp,
                "humidity":    hum,
                "description": desc,
                "wind_speed":  wind,
                "rain_today":  rain,
                "rain_3d":     rain_3d,
            },
        )
