"""
Crop lifecycle history module — weather since planting date.

Data source: Open-Meteo Archive API (ERA5 reanalysis, free, no key required).
Fetches daily weather from the crop's planting date to today and produces
an agronomic summary (total rain, humid days, heavy rain events, etc.).

The summary is cached in the crop_plots.history_json column and refreshed
once per day — ERA5 data doesn't change, so daily is sufficient.
"""

import json
from datetime import date, datetime, timezone, timedelta

import httpx

from config import DB_PATH
from core.geocode import resolve
from db.conn import get_db
from .base import BaseModule, ModuleContext

_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


async def fetch_history(lat: float, lon: float, start: date, end: date) -> dict:
    """
    Fetch daily weather from the ERA5 archive for a coordinate range and date window.
    Returns the raw Open-Meteo JSON response dict.
    Raises httpx exceptions on network failure (caller handles).
    """
    async with httpx.AsyncClient(timeout=30) as c:
        r = await c.get(_ARCHIVE_URL, params={
            "latitude":   lat,
            "longitude":  lon,
            "start_date": start.isoformat(),
            "end_date":   end.isoformat(),
            "daily": ",".join([
                "temperature_2m_max",
                "temperature_2m_min",
                "precipitation_sum",
                "relative_humidity_2m_max",
                "relative_humidity_2m_min",
                "weather_code",
            ]),
            "timezone": "auto",
        })
        r.raise_for_status()
        return r.json()


def summarise(data: dict, planted_at: date) -> dict:
    """
    Distil raw daily ERA5 data into an agronomic summary dict.

    Computed fields:
      - days_since_plant       : age of the crop in days
      - total_rain_mm          : cumulative rainfall since planting
      - avg_max_temp_c         : average daily maximum temperature
      - humid_days_over80      : count of days where max humidity exceeded 80 %
                                 (high fungal disease risk threshold)
      - heavy_rain_days        : count of days with >20 mm rain (waterlogging risk)
      - last_7d_rain_mm        : rainfall in the last 7 days
      - last_7d_humid_days     : humid days (>80 %) in the last 7 days
    """
    daily = data.get("daily", {})
    rain    = daily.get("precipitation_sum", [])
    t_max   = daily.get("temperature_2m_max", [])
    hum_max = daily.get("relative_humidity_2m_max", [])

    days_since = (date.today() - planted_at).days

    total_rain      = sum(r for r in rain if r is not None)
    avg_t_max       = sum(t for t in t_max if t is not None) / max(len(t_max), 1)
    humid_days      = sum(1 for h in hum_max if h is not None and h > 80)
    heavy_rain_days = sum(1 for r in rain if r is not None and r > 20)

    recent_rain  = sum(r for r in rain[-7:] if r is not None)
    recent_humid = sum(1 for h in hum_max[-7:] if h is not None and h > 80)

    return {
        "planted_at":         planted_at.isoformat(),
        "days_since_plant":   days_since,
        "total_rain_mm":      round(total_rain, 1),
        "avg_max_temp_c":     round(avg_t_max, 1),
        "humid_days_over80":  humid_days,
        "heavy_rain_days":    heavy_rain_days,
        "last_7d_rain_mm":    round(recent_rain, 1),
        "last_7d_humid_days": recent_humid,
    }


class CropHistoryModule(BaseModule):
    """
    Fetches ERA5 weather history for a specific crop plot (identified by plot_id).
    Caches the summary in crop_plots.history_json; refreshes once per day.
    """
    name = "crop_history"

    def __init__(self, plot_id: int | None = None):
        self._plot_id = plot_id

    async def get_context(self, crop: str, location: str, date: str) -> ModuleContext:
        """
        Read plot metadata, check daily cache, fetch ERA5 if stale, return ModuleContext.
        Returns unavailable context if no plot_id is set or plot is not found.

        Signature matches BaseModule.get_context; `date` is accepted for contract
        compatibility but unused (the planting date comes from the stored plot row).
        """
        if not self._plot_id:
            return ModuleContext(
                module_name=self.name, available=False,
                summary="Crop history: no plot linked to this analysis",
            )

        with get_db() as con:
            row = con.execute(
                "SELECT planted_at, lat, lon, location, history_json FROM crop_plots WHERE id = ?",
                (self._plot_id,)
            ).fetchone()

        if not row:
            return ModuleContext(
                module_name=self.name, available=False,
                summary=f"Crop history: plot {self._plot_id} not found",
            )

        planted_at_str, lat, lon, plot_location, cached_json = row
        planted_at = date.fromisoformat(planted_at_str)
        today      = date.today()

        # Return cached summary if it was computed today (ERA5 data is daily anyway).
        if cached_json:
            h = json.loads(cached_json)
            if h.get("_fetched_date") == today.isoformat():
                return self._build_context(h, plot_location)

        # Geocode if coordinates were not stored when the plot was created.
        if not lat or not lon:
            coords = await resolve(plot_location or location)
            if not coords:
                return ModuleContext(
                    module_name=self.name, available=False,
                    summary=f"Crop history: could not geocode '{plot_location or location}'",
                )
            lat, lon, _ = coords

        try:
            raw          = await fetch_history(lat, lon, planted_at, today)
            summary_data = summarise(raw, planted_at)
            summary_data["_fetched_date"] = today.isoformat()

            with get_db() as con:
                con.execute(
                    "UPDATE crop_plots SET lat = ?, lon = ?, history_json = ? WHERE id = ?",
                    (lat, lon, json.dumps(summary_data), self._plot_id)
                )

            return self._build_context(summary_data, plot_location or location)
        except Exception as e:
            return ModuleContext(
                module_name=self.name, available=False,
                summary=f"Crop history: failed to fetch weather history — {e}",
            )

    def _build_context(self, h: dict, location: str) -> ModuleContext:
        """Format a summarise() dict into a human-readable ModuleContext summary."""
        days    = h.get("days_since_plant", "?")
        rain    = h.get("total_rain_mm", "?")
        temp    = h.get("avg_max_temp_c", "?")
        humid   = h.get("humid_days_over80", "?")
        heavy   = h.get("heavy_rain_days", "?")
        r7      = h.get("last_7d_rain_mm", "?")
        h7      = h.get("last_7d_humid_days", "?")
        planted = h.get("planted_at", "?")

        summary = (
            f"Since planting ({planted}, {days} days ago) at {location}: "
            f"total rain {rain}mm, avg max temp {temp}°C, "
            f"{humid} high-humidity days (>80%), {heavy} heavy rain days (>20mm). "
            f"Last 7 days: {r7}mm rain, {h7} humid days."
        )

        return ModuleContext(
            module_name=self.name,
            available=True,
            summary=summary,
            detail=h,
        )
