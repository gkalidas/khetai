"""
Farming API — FastAPI server exposing the crop disease advisory system.

Endpoints:
  GET  /                  → serve the web UI (static/index.html)
  POST /api/plots         → register a crop plot
  GET  /api/plots         → list all registered plots
  POST /api/analyse       → analyse a crop photo and return an advisory
  POST /api/ask           → answer a free-form farming question (weather + soil + KB)
  GET  /api/history       → last 30 analysis results
  GET  /api/status        → Ollama health + available models

Analysis pipeline (POST /api/analyse):
  1. ClassifierModule   — ONNX disease classifier (fast, primary path)
  2. PhotoModule        — LLaVA vision LLM fallback (only when no ONNX model)
  3. WeatherModule      — current weather + 3-day forecast (Open-Meteo)
  4. SoilModule         — soil properties at 0–30 cm (SoilGrids)
  5. CropHistoryModule  — ERA5 weather since planting (if plot_id supplied)
  6. inference.run()    — text LLM synthesises all module outputs into JSON advisory
"""

import asyncio
import base64
import json
from datetime import datetime, date, timezone
from pathlib import Path
from typing import Optional

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
from core import inference, registry
from core.exif import extract as exif_extract
from core.geocode import resolve as geocode_resolve
from db.conn import get_db
from db.setup import init as db_init
from modules.base import ModuleContext
from modules.classifier import ClassifierModule
from modules.crop_history import CropHistoryModule
from modules.photo import PhotoModule
from modules.soil import SoilModule
from modules.weather import WeatherModule

# ── bootstrap ─────────────────────────────────────────────────────────────────
db_init()

upload_dir = Path(config.UPLOAD_DIR)
upload_dir.mkdir(exist_ok=True)
Path(config.MODELS_DIR).mkdir(exist_ok=True)

photo_mod      = PhotoModule()
classifier_mod = ClassifierModule(model_dir=config.MODELS_DIR)

registry.register(WeatherModule())
registry.register(SoilModule())

# ── app ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="Farming")
app.mount("/static", StaticFiles(directory="static"), name="static")


async def gather_contexts(crop: str, location: str, date: str) -> list:
    """
    Run every registered parameter module's get_context() concurrently and
    return the resulting ModuleContext list (registration order preserved).

    Each module makes independent network calls (weather, soil), so running
    them with asyncio.gather instead of a sequential loop roughly halves the
    wall-clock time. A module that raises is converted to an unavailable
    ModuleContext rather than failing the whole request.
    """
    mods    = registry.all_modules()
    results = await asyncio.gather(
        *(m.get_context(crop=crop, location=location, date=date) for m in mods),
        return_exceptions=True,
    )
    ctxs = []
    for mod, res in zip(mods, results):
        if isinstance(res, Exception):
            ctxs.append(ModuleContext(
                module_name=mod.name, available=False,
                summary=f"{mod.name}: error ({res})",
            ))
        else:
            ctxs.append(res)
    return ctxs


@app.get("/")
async def root():
    """Serve the single-page web UI."""
    return FileResponse("static/index.html")


@app.post("/api/plots")
async def create_plot(
    crop:     str        = Form(...),
    location: str        = Form(...),
    notes:    str        = Form(""),
    image:    UploadFile = File(None),
):
    """
    Register a new crop plot.

    If a planting photo is supplied, EXIF DateTimeOriginal is used as planted_at
    and GPS coordinates are extracted. Missing coords are geocoded from location string.
    """
    planted_at = date.today().isoformat()
    lat = lon = None

    if image:
        img_bytes = await image.read()
        meta      = exif_extract(img_bytes)
        if meta.taken_at:
            planted_at = meta.taken_at.date().isoformat()
        if meta.lat and meta.lon:
            lat, lon = meta.lat, meta.lon

    if not lat or not lon:
        coords = await geocode_resolve(location)
        if coords:
            lat, lon, _ = coords

    ts = datetime.now(timezone.utc).isoformat()
    with get_db() as con:
        cur = con.execute(
            "INSERT INTO crop_plots (created_at, crop, location, planted_at, lat, lon, notes) VALUES (?,?,?,?,?,?,?)",
            (ts, crop, location, planted_at, lat, lon, notes),
        )
        plot_id = cur.lastrowid

    return JSONResponse({
        "plot_id":    plot_id,
        "crop":       crop,
        "location":   location,
        "planted_at": planted_at,
        "lat":        lat,
        "lon":        lon,
    })


@app.get("/api/plots")
async def list_plots():
    """Return all registered crop plots, newest first."""
    with get_db() as con:
        rows = con.execute(
            "SELECT id, crop, location, planted_at, notes FROM crop_plots ORDER BY id DESC"
        ).fetchall()
    return [
        {"id": r[0], "crop": r[1], "location": r[2], "planted_at": r[3], "notes": r[4]}
        for r in rows
    ]


class AskRequest(BaseModel):
    query:    str
    crop:     str = ""
    location: str = ""


@app.post("/api/ask")
async def ask(req: AskRequest):
    """
    Answer a free-form farming question using the same context pipeline as /api/analyse
    but without needing a photo.

    Pipeline:
      1. WeatherModule  — current conditions + 3-day forecast (Open-Meteo)
      2. SoilModule     — soil pH, nitrogen, clay% (SoilGrids)
      3. inference.run_text_query() — LLM answers the question using context + KB

    Returns: { "reply": str, "modules": [{ module, available, summary }] }
    """
    today      = datetime.now(timezone.utc).date().isoformat()
    param_ctxs = await gather_contexts(crop=req.crop, location=req.location, date=today)

    reply = await inference.run_text_query(
        query=req.query,
        crop=req.crop,
        contexts=param_ctxs,
    )

    return JSONResponse({
        "reply": reply,
        "modules": [
            {"module": c.module_name, "available": c.available, "summary": c.summary}
            for c in param_ctxs
        ],
    })


@app.post("/api/analyse")
async def analyse(
    crop:    str          = Form(...),
    location: str         = Form(""),
    plot_id: Optional[int] = Form(None),
    image:   UploadFile   = File(...),
):
    """
    Run the full analysis pipeline on an uploaded crop photo.

    Pipeline:
      1. Save image to uploads/.
      2. ClassifierModule (ONNX) → falls back to PhotoModule (vision LLM) if no model.
      3. All registered parameter modules (weather, soil) run concurrently.
      4. CropHistoryModule runs if plot_id is provided.
      5. inference.run() synthesises all context into a structured JSON advisory.
      6. Result persisted to the analyses table.

    Returns the advisory JSON plus per-module summaries for the UI.
    """
    img_bytes = await image.read()
    if not img_bytes:
        raise HTTPException(400, "Empty image upload")

    ts       = datetime.now(timezone.utc)
    # Sanitise the client-supplied filename: strip any directory components so a
    # crafted name like "../../etc/x" cannot escape the uploads directory.
    safe_name = Path(image.filename or "upload").name or "upload"
    img_path  = Path(config.UPLOAD_DIR) / f"{ts.strftime('%Y%m%d_%H%M%S')}_{safe_name}"
    img_path.write_bytes(img_bytes)
    today    = ts.date().isoformat()

    # Primary path: fast ONNX classifier. Fallback: vision LLM (slower, no model needed).
    classifier_ctx = await classifier_mod.classify(img_bytes, crop)
    if classifier_ctx.available:
        photo_ctx = classifier_ctx
    else:
        img_b64   = base64.b64encode(img_bytes).decode()
        photo_ctx = await photo_mod.analyze(img_b64, crop)

    # Run all registered parameter modules (weather, soil) concurrently.
    param_ctxs = await gather_contexts(crop=crop, location=location, date=today)

    # ERA5 crop history only when a plot is linked (provides planting date + coordinates).
    if plot_id:
        history_ctx = await CropHistoryModule(plot_id=plot_id).get_context(
            crop=crop, location=location, date=today
        )
        param_ctxs.append(history_ctx)

    all_ctxs = [photo_ctx] + param_ctxs

    # Text LLM synthesises all module outputs into a structured advisory.
    result = await inference.run(crop=crop, contexts=all_ctxs)

    modules_summary = [
        {"module": c.module_name, "available": c.available, "summary": c.summary}
        for c in all_ctxs
    ]
    with get_db() as con:
        con.execute(
            """INSERT INTO analyses
               (created_at, crop, location, image_path, visual_diag, result_json, modules_json)
               VALUES (?,?,?,?,?,?,?)""",
            (
                ts.isoformat(), crop, location, str(img_path),
                photo_ctx.detail.get("raw_diagnosis", photo_ctx.summary),
                json.dumps(result),
                json.dumps(modules_summary),
            ),
        )

    return JSONResponse({
        "result":           result,
        "visual_diagnosis": photo_ctx.detail.get("raw_diagnosis", photo_ctx.summary),
        "modules":          modules_summary,
    })


@app.get("/api/history")
async def history():
    """Return the last 30 analysis results, newest first."""
    with get_db() as con:
        rows = con.execute(
            "SELECT id, created_at, crop, location, result_json FROM analyses ORDER BY id DESC LIMIT 30"
        ).fetchall()
    return [
        {"id": r[0], "created_at": r[1], "crop": r[2], "location": r[3], "result": json.loads(r[4])}
        for r in rows
    ]


@app.get("/api/status")
async def status():
    """
    Health check: returns Ollama availability, loaded models, and available ONNX classifiers.
    Used by personal_assistant's farming_client.is_running() to check if this server is up.
    """
    try:
        async with httpx.AsyncClient(timeout=3) as c:
            r      = await c.get(f"{config.OLLAMA_URL}/api/tags")
            models = [m["name"] for m in r.json().get("models", [])]
    except Exception:
        models = []

    classifier_models = [p.stem for p in Path(config.MODELS_DIR).glob("*.onnx")]

    return {
        "ollama":            bool(models),
        "ollama_models":     models,
        "vision_model":      config.VISION_MODEL,
        "text_model":        config.TEXT_MODEL,
        "classifier_models": classifier_models,
    }
