"""
Self-contained smoke tests for the farming project — no pytest required.

Run with:  python tests/test_smoke.py
Exercises the pure/offline logic (no network, no Ollama, no real model):
  - EXIF parsing helpers
  - classifier softmax / entropy / preprocessing / missing-model fallback
  - crop-history summarise, soil & weather context builders
  - geocode in-process cache, module registry, DB round-trip
  - upload filename sanitisation (path-traversal fix)
  - concurrent gather_contexts helper

Every network-touching call is either avoided or fed synthetic data, so this
runs fully offline and deterministically.
"""

import asyncio
import io
import os
import sys
import tempfile
from datetime import date
from pathlib import Path

# Use a throwaway DB so tests never touch the real farming.db.
_TMP_DB = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
os.environ["FARMING_DB"] = _TMP_DB

# Make the project root importable when run as `python tests/test_smoke.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image

_passed = 0
_failed = 0


def check(name: str, cond: bool):
    global _passed, _failed
    if cond:
        _passed += 1
        print(f"  ok   {name}")
    else:
        _failed += 1
        print(f"  FAIL {name}")


def _png_bytes(color=(120, 30, 30)) -> bytes:
    """Return raw PNG bytes for a small solid-colour test image (no EXIF)."""
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


# ── core.exif ──────────────────────────────────────────────────────────────────
def test_exif():
    from core import exif

    check("exif._parse_dt valid", exif._parse_dt("2024:05:01 10:20:30").year == 2024)
    check("exif._parse_dt none", exif._parse_dt(None) is None)
    check("exif._parse_dt garbage", exif._parse_dt("not-a-date") is None)

    # 12°30'00\" N → 12.5
    check("exif._dms north", abs(exif._dms((12, 30, 0), "N") - 12.5) < 1e-6)
    check("exif._dms south sign", exif._dms((12, 30, 0), "S") < 0)

    check("exif._join", exif._join("Apple", "iPhone") == "Apple iPhone")
    check("exif._join empty", exif._join(None, "") is None)

    # Non-image bytes and EXIF-less PNG both yield all-None without raising.
    m1 = exif.extract(b"not an image")
    check("exif.extract garbage safe", m1.taken_at is None and m1.lat is None)
    m2 = exif.extract(_png_bytes())
    check("exif.extract no-exif png", m2.lat is None and m2.device is None)


# ── modules.classifier ──────────────────────────────────────────────────────────
def test_classifier():
    from modules import classifier as clf

    s = clf._softmax(np.array([2.0, 1.0, 0.1]))
    check("softmax sums to 1", abs(s.sum() - 1.0) < 1e-6)
    check("softmax order preserved", s[0] > s[1] > s[2])
    # Numerical stability: huge logits must not overflow to nan/inf.
    big = clf._softmax(np.array([1000.0, 999.0, 998.0]))
    check("softmax stable on large", np.isfinite(big).all())

    certain = clf._norm_entropy(np.array([1.0, 0.0, 0.0]))
    uniform = clf._norm_entropy(np.array([1 / 3, 1 / 3, 1 / 3]))
    check("entropy certain ~0", certain < 1e-3)
    check("entropy uniform ~1", abs(uniform - 1.0) < 1e-6)

    arr = clf.ClassifierModule()._preprocess(_png_bytes())
    check("preprocess shape", arr.shape == (1, 3, 224, 224))
    check("preprocess dtype", arr.dtype == np.float32)


async def test_classifier_missing_model():
    from modules.classifier import ClassifierModule

    # No model dir → classify must report unavailable, never raise.
    ctx = await ClassifierModule(model_dir="/nonexistent_models_xyz").classify(
        _png_bytes(), "pomegranate"
    )
    check("classifier missing model unavailable", ctx.available is False)
    check("classifier missing model flagged", ctx.detail.get("model_missing") is True)


# ── modules.crop_history.summarise ──────────────────────────────────────────────
def test_summarise():
    from modules.crop_history import summarise

    data = {
        "daily": {
            "precipitation_sum":        [0, 25, 5, 0, 30, 2, 1, 0],
            "temperature_2m_max":       [30, 32, 31, 33, 34, 30, 29, 31],
            "relative_humidity_2m_max": [70, 85, 90, 60, 95, 50, 82, 40],
        }
    }
    s = summarise(data, date.today())
    check("summarise total_rain", s["total_rain_mm"] == 63.0)
    check("summarise heavy_rain_days", s["heavy_rain_days"] == 2)   # 25, 30 > 20
    check("summarise humid_days_over80", s["humid_days_over80"] == 4)  # 85,90,95,82
    check("summarise has avg_max_temp", "avg_max_temp_c" in s)

    # Empty data must not divide-by-zero or raise.
    s2 = summarise({"daily": {}}, date.today())
    check("summarise empty safe", s2["total_rain_mm"] == 0)


# ── modules.soil._build_context ─────────────────────────────────────────────────
def test_soil_build():
    from modules.soil import SoilModule

    data = {"properties": {"layers": [
        {"name": "phh2o",    "depths": [{"label": "0-30cm", "values": {"mean": 65}}]},
        {"name": "nitrogen", "depths": [{"label": "0-30cm", "values": {"mean": 150}}]},
        {"name": "clay",     "depths": [{"label": "0-30cm", "values": {"mean": 220}}]},
    ]}}
    ctx = SoilModule()._build_context(data, "Solapur")
    check("soil available", ctx.available is True)
    check("soil pH scaled /10", ctx.detail["ph"] == 6.5)
    check("soil nitrogen scaled /100", ctx.detail["nitrogen_g_kg"] == 1.5)
    check("soil clay scaled /10", ctx.detail["clay_pct"] == 22.0)

    empty = SoilModule()._build_context({"properties": {"layers": []}}, "Nowhere")
    check("soil no-data unavailable", empty.available is False)


# ── modules.weather._build_context ──────────────────────────────────────────────
def test_weather_build():
    from modules.weather import WeatherModule

    data = {
        "_resolved_name": "Nashik",
        "current": {"temperature_2m": 31, "relative_humidity_2m": 60,
                    "precipitation": 0, "wind_speed_10m": 9, "weather_code": 2},
        "daily": {"precipitation_sum": [1.0, 2.0, 3.0]},
    }
    ctx = WeatherModule()._build_context(data)
    check("weather available", ctx.available is True)
    check("weather rain_3d sum", ctx.detail["rain_3d"] == 6.0)
    check("weather desc decoded", ctx.detail["description"] == "partly cloudy")


# ── core.geocode cache ──────────────────────────────────────────────────────────
async def test_geocode_cache():
    from core import geocode

    geocode._cache.clear()
    geocode._cache["solapur"] = (17.6, 75.9, "Solapur")
    got = await geocode.resolve("  Solapur  ")   # case + whitespace normalised
    check("geocode cache hit", got == (17.6, 75.9, "Solapur"))
    check("geocode empty -> None", (await geocode.resolve("")) is None)


# ── core.registry ───────────────────────────────────────────────────────────────
def test_registry():
    from core import registry
    from modules.base import BaseModule, ModuleContext

    class Dummy(BaseModule):
        name = "dummy_test"
        async def get_context(self, crop, location, date):
            return ModuleContext(self.name, True, "ok")

    d = Dummy()
    registry.register(d)
    check("registry get", registry.get("dummy_test") is d)
    check("registry all includes", d in registry.all_modules())
    check("registry miss -> None", registry.get("does_not_exist") is None)


# ── db round-trip ───────────────────────────────────────────────────────────────
def test_db_roundtrip():
    from db.setup import init
    from db.conn import get_db

    init()
    with get_db() as con:
        con.execute(
            "INSERT INTO analyses (created_at, crop, result_json) VALUES (?,?,?)",
            ("2026-01-01T00:00:00", "pomegranate", "{}"),
        )
    with get_db() as con:
        row = con.execute("SELECT crop FROM analyses LIMIT 1").fetchone()
    check("db insert+read", row["crop"] == "pomegranate")  # Row access by name


# ── upload filename sanitisation (path-traversal fix) ───────────────────────────
def test_filename_sanitisation():
    # The fix uses Path(name).name to drop directory components.
    check("traversal stripped", Path("../../etc/passwd").name == "passwd")
    check("absolute stripped", Path("/etc/cron.d/evil").name == "evil")
    check("plain kept", Path("leaf.jpg").name == "leaf.jpg")


# ── main.gather_contexts concurrency ────────────────────────────────────────────
async def test_gather_contexts():
    import main
    from core import registry
    from modules.base import BaseModule, ModuleContext

    # Replace the live registry with two slow modules and one that raises.
    registry._registry.clear()

    class Slow(BaseModule):
        def __init__(self, nm): self.name = nm
        async def get_context(self, crop, location, date):
            await asyncio.sleep(0.2)
            return ModuleContext(self.name, True, f"{self.name} done")

    class Boom(BaseModule):
        name = "boom"
        async def get_context(self, crop, location, date):
            raise RuntimeError("kaboom")

    registry.register(Slow("a"))
    registry.register(Slow("b"))
    registry.register(Boom())

    loop  = asyncio.get_event_loop()
    start = loop.time()
    ctxs  = await main.gather_contexts(crop="x", location="y", date="2026-01-01")
    elapsed = loop.time() - start

    check("gather runs concurrently (<0.4s)", elapsed < 0.4)   # 2×0.2s serial would be 0.4s+
    check("gather returns all modules", len(ctxs) == 3)
    boom = next(c for c in ctxs if c.module_name == "boom")
    check("gather converts exception to unavailable", boom.available is False)


def main_runner():
    print("Running farming smoke tests...\n")
    test_exif()
    test_classifier()
    asyncio.run(test_classifier_missing_model())
    test_summarise()
    test_soil_build()
    test_weather_build()
    asyncio.run(test_geocode_cache())
    test_registry()
    test_db_roundtrip()
    test_filename_sanitisation()
    asyncio.run(test_gather_contexts())

    print(f"\n{_passed} passed, {_failed} failed")
    # Clean up the throwaway DB (and WAL/SHM sidecars).
    for suffix in ("", "-wal", "-shm"):
        try:
            os.unlink(_TMP_DB + suffix)
        except OSError:
            pass
    sys.exit(1 if _failed else 0)


if __name__ == "__main__":
    main_runner()
