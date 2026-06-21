# CODEREF — Farming Project Single Source of Truth

Quick orientation for any AI tool or developer. Read this before touching any file.
Last updated: 2026-06-21.

---

## Architecture in one paragraph

FastAPI server (`main.py`, port 5002) accepts a crop photo + location via `POST /api/analyse`.
It runs an **ONNX disease classifier** (MobileNetV2 head, `modules/classifier.py`) as the primary path,
falling back to a **vision LLM** (LLaVA via Ollama, `modules/photo.py`) when no model file exists.
In parallel it collects **weather** (Open-Meteo, `modules/weather.py`), **soil** (SoilGrids ISRIC,
`modules/soil.py`), and optionally **crop lifecycle history** (ERA5 archive, `modules/crop_history.py`).
All module outputs feed a **text LLM** (Ollama, `core/inference.py`) which synthesises them into a
structured JSON advisory. Results go into SQLite (`farming.db`) via a central context manager
(`db/conn.py`). Web UI is served from `static/`.

---

## File map

```
farming/
├── main.py                   API entrypoint — all HTTP endpoints
├── config.py                 All env-var config (OLLAMA_URL, DB_PATH, models, etc.)
├── run.sh                    Single-command launcher — delegates to deploy/start.sh
├── CODEREF.md                ← you are here
│
├── core/
│   ├── inference.py          Text LLM advisory synthesis (prompt + JSON parse)
│   ├── registry.py           Module registry — register/get/list parameter modules
│   ├── geocode.py            Nominatim geocoding with in-process cache
│   └── exif.py               EXIF metadata extractor (date, GPS, device)
│
├── modules/
│   ├── base.py               BaseModule ABC + ModuleContext dataclass
│   ├── classifier.py         ONNX MobileNetV2 classifier (primary diagnosis)
│   ├── photo.py              Vision LLM fallback (no ONNX model)
│   ├── weather.py            Open-Meteo forecast + DB cache
│   ├── soil.py               SoilGrids REST API (pH, N, OC, clay, sand)
│   └── crop_history.py       ERA5 archive weather since planting date
│
├── db/
│   ├── conn.py               SQLite context manager (get_db())
│   └── setup.py              Table creation on startup (init())
│
├── crops/
│   └── pomegranate.json      Knowledge base: diseases, symptoms, sprays, timelines
│
├── models/
│   └── pomegranate.onnx      Trained classifier (+ .onnx.data weight shard)
│
├── train/
│   ├── fine_tune.py          MobileNetV2 fine-tuning script (PyTorch → ONNX export)
│   └── evaluate.py           Evaluation + confusion matrix
│
├── deploy/
│   └── start.sh              Activates evn_farming venv, starts uvicorn on PORT
│
└── static/
    └── index.html            Single-page web UI
```

---

## Shared contracts

### `ModuleContext` (`modules/base.py`)
Every parameter module returns this dataclass:
```python
@dataclass
class ModuleContext:
    module_name: str    # snake_case e.g. "weather", "classifier"
    available:   bool   # False = module couldn't run; inference skips it
    summary:     str    # injected verbatim into LLM prompt
    detail:      dict   # structured data forwarded to UI (not sent to LLM)
```

### `BaseModule` (`modules/base.py`)
```python
class BaseModule(ABC):
    name: str           # must be set; used as registry key
    async def get_context(crop, location, date) -> ModuleContext
```
Adding a new parameter module = one new file that subclasses this + one `registry.register()` call in `main.py`.

### `get_db()` (`db/conn.py`)
Central SQLite context manager. Use this everywhere — never call `sqlite3.connect()` directly.
```python
with get_db() as con:
    con.execute(...)    # commit on clean exit, always closes
```
Config: reads `DB_PATH` from `config.py`.

---

## Config (`config.py`)

| Variable | Env var | Default | Purpose |
|---|---|---|---|
| `OLLAMA_URL` | `OLLAMA_URL` | `http://localhost:11434` | Ollama API base |
| `VISION_MODEL` | `VISION_MODEL` | `llama3.2-vision:11b` | Vision LLM (fallback) |
| `TEXT_MODEL` | `TEXT_MODEL` | `llama3:latest` | Advisory synthesis LLM |
| `DB_PATH` | `FARMING_DB` | `farming.db` | SQLite database file |
| `UPLOAD_DIR` | `UPLOAD_DIR` | `uploads` | Saved crop photos |
| `MODELS_DIR` | `MODELS_DIR` | `models` | ONNX model files |
| `PORT` | `PORT` | `5002` | uvicorn listen port |

Linux `.env` override: `TEXT_MODEL=llama3.2:3b`, `VISION_MODEL=llava:7b` (lighter for i3-4005U).

---

## Database (`db/`)

**`db/setup.py` → `init()`** — call once at startup; creates all tables with `IF NOT EXISTS`.

Three tables:

| Table | Key columns | Purpose |
|---|---|---|
| `analyses` | `id, created_at, crop, location, image_path, result_json, modules_json` | Every `/api/analyse` result |
| `weather_cache` | `location TEXT PK, fetched_at, data_json` | Open-Meteo responses (TTL: 6 h) |
| `crop_plots` | `id, crop, location, planted_at, lat, lon, history_json` | Registered farm plots |

---

## Endpoints (`main.py`)

| Method | Path | Handler | Purpose |
|---|---|---|---|
| `GET` | `/` | `root()` | Serve `static/index.html` |
| `POST` | `/api/plots` | `create_plot()` | Register plot; extracts EXIF date+GPS if photo provided |
| `GET` | `/api/plots` | `list_plots()` | All plots, newest first |
| `POST` | `/api/analyse` | `analyse()` | Full analysis pipeline (see below) |
| `GET` | `/api/history` | `history()` | Last 30 analysis results |
| `GET` | `/api/status` | `status()` | Ollama health + loaded models + ONNX classifiers |

### `/api/analyse` pipeline
1. Save image to `uploads/`
2. `ClassifierModule.classify(image_bytes, crop)` → if `available=False`, call `PhotoModule.analyze()`
3. All `registry.all_modules()` (weather, soil) → `get_context(crop, location, date)`
4. If `plot_id` provided: `CropHistoryModule.get_context()`
5. `inference.run(crop, contexts)` → text LLM → structured JSON
6. Write to `analyses` table via `get_db()`

---

## Core modules

### `core/inference.py`

**`_load_kb(crop, condition="")`**
- Loads `crops/<crop>.json`
- If `condition` matches a disease key, returns only that disease's entry (prevents LLM mixing up spray recipes)
- Returns `""` if file missing

**`run(crop, contexts) → dict`**
- Builds `context_block` from all `available=True` module summaries
- Detects classifier's `condition` to narrow KB
- POST to Ollama `/api/generate` (timeout 120 s)
- Extracts `{...}` substring from response, parses JSON
- On failure: `{"error": ..., "raw": ...}`

**`_PROMPT`** — hardcoded template with invariant rules:
- Spray timing: delay contact sprays (copper, mancozeb) in rain/humidity >85%, avoid 11am–3pm if >35°C
- Soil type implications for drainage and fungal risk
- KB priority: exact products/dosages only, no hallucinated doses
- Uncertain classifier → uncertain advisory

### `core/registry.py`

Simple in-memory module registry. Only parameter modules go here (weather, soil).
Classifier and photo modules are called directly from `main.py`.

| Function | Purpose |
|---|---|
| `register(module)` | Add a `BaseModule` instance; keyed by `module.name` |
| `get(name)` | Retrieve by name or `None` |
| `all_modules()` | Return all registered modules (list) |

### `core/geocode.py`

**`resolve(location_str) → (lat, lon, display_name) | None`**
- Calls Nominatim (OpenStreetMap) API
- In-process LRU-style cache: `_cache: dict[str, tuple]`
- Returns `None` if string is empty or network fails

### `core/exif.py`

**`extract(image_bytes) → ImageMeta`** — never raises; returns `None` fields for missing EXIF.

`ImageMeta` fields: `taken_at` (datetime), `lat`, `lon` (decimal degrees), `device` ("Make Model").

Private helpers (all return `None` on failure):
- `_parse_dt(raw)` — EXIF `"YYYY:MM:DD HH:MM:SS"` → `datetime`
- `_parse_gps(gps_info)` → `(lat, lon)` decimal degrees
- `_dms(dms, ref)` — degrees/minutes/seconds + hemisphere → signed float
- `_join(*parts)` — space-join non-empty strings

---

## Modules

### `modules/classifier.py` — `ClassifierModule`

Primary diagnosis path. Requires `models/<crop>.onnx`.

| Method | Purpose |
|---|---|
| `_load(crop)` | Lazy-load + cache `onnxruntime.InferenceSession`; returns `None` if model missing |
| `_preprocess(image_bytes)` | Decode → resize 224×224 → ImageNet normalise → `(1,3,224,224)` float32 |
| `classify(image_bytes, crop)` | Run inference; returns `available=False` if no model |
| `get_context(...)` | Stub; real entry is `classify()` |

Key constants:
- `CROP_LABELS["pomegranate"]` — 7 classes, alphabetical (must match training folder order)
- `_CONF_THRESHOLD = 0.65` — below this → `uncertain=True`
- `_ENTROPY_THRESHOLD = 0.50` — normalised Shannon entropy; >0.5 → uncertain
- Uncertainty triggers hedged advisory language in the prompt

### `modules/photo.py` — `PhotoModule`

Vision LLM fallback. Only called when `ClassifierModule` returns `available=False`.

**`analyze(image_b64, crop) → ModuleContext`**
- POST base64 image to Ollama `/api/generate` with VISION_MODEL (timeout 120 s)
- Returns `detail={"raw_diagnosis": ...}` for `main.py` to extract `visual_diag`

### `modules/weather.py` — `WeatherModule`

**`get_context(crop, location, date) → ModuleContext`**
- Geocode → check `weather_cache` (6 h TTL) → fetch Open-Meteo → cache → build context
- Graceful: returns `available=False` on geocode fail or network error

**`_get_cached(key)`** — reads from `weather_cache` via `get_db()`; returns `None` if stale  
**`_save_cache(key, data)`** — upserts into `weather_cache`  
**`_build_context(data)`** — formats current conditions + 3-day rain total into summary

### `modules/soil.py` — `SoilModule`

**`get_context(crop, location, date) → ModuleContext`**
- Geocode → fetch SoilGrids REST v2 → `_build_context()`

**`_build_context(data, name)`** — unit-converts SoilGrids scaled values:
- `phh2o` ÷ 10 → pH, `nitrogen` ÷ 100 → g/kg, `ocd` ÷ 10 → g/kg, `clay`/`sand` ÷ 10 → %
- Returns `available=False` if no layer data

### `modules/crop_history.py` — `CropHistoryModule`

Only runs when `plot_id` is provided. Fetches ERA5 weather from planting date to today.

**`fetch_history(lat, lon, start, end) → dict`** — ERA5 archive API call; raises on network error  
**`summarise(data, planted_at) → dict`** — computes: `days_since_plant`, `total_rain_mm`, `avg_max_temp_c`,
`humid_days_over80` (>80% humidity), `heavy_rain_days` (>20mm), `last_7d_rain_mm`, `last_7d_humid_days`  
**`get_context(crop, location, date_str)`** — reads plot from DB, checks daily cache in `history_json`,
fetches if stale, updates DB, returns `ModuleContext`  
**`_build_context(h, location)`** — formats summary dict into human-readable ModuleContext string

---

## Training (`train/`)

| File | Purpose |
|---|---|
| `fine_tune.py` | Loads pretrained MobileNetV2, replaces classifier head, fine-tunes on `combined_7class/` dataset, exports to `models/pomegranate.onnx` |
| `evaluate.py` | Loads the ONNX model, runs on test set, prints per-class accuracy + confusion matrix |

Training dataset: `combined_7class/` — 7 disease folders, alphabetically sorted (order defines `CROP_LABELS`).

---

## Knowledge base (`crops/pomegranate.json`)

Structure:
```json
{
  "primary_region": "...",
  "dominant_variety": "...",
  "diseases": {
    "Alternaria Fruit Spot": {
      "causal_agent": "...",
      "visual_symptoms": "...",
      "favourable_conditions": "...",
      "immediate_actions": [...],
      "preventive_measures": [...],
      "do_not": [...],
      "watch_for": [...],
      "timeline": "..."
    }
  }
}
```
Disease keys must match `CROP_LABELS["pomegranate"]` exactly for KB narrowing to work.

---

## Integration: personal_assistant

The `personal_assistant` project at `/home/ganesh/projects/personal_assistant/` connects via:
- `farming_client.py` → `GET /api/status` (is server up?), `POST /api/analyse` (run diagnosis)
- Router sends farming-related queries to this server
- `/api/status` is the health check endpoint (`personal_assistant.is_running()`)

---

## How to add a new parameter module

1. Create `modules/<name>.py`, subclass `BaseModule`, implement `async def get_context(...)`.
2. `registry.register(MyModule())` in `main.py` bootstrap section.
3. Add entry to this CODEREF under "Modules".
4. No other changes needed — `main.py` calls `registry.all_modules()` automatically.

## How to add a new crop classifier

1. Collect labelled images, arrange in `combined_<n>class/<ClassName>/` folders (alphabetical).
2. Update `CROP_LABELS["<cropname>"]` in `modules/classifier.py` to match folder names.
3. Run `train/fine_tune.py` → outputs `models/<cropname>.onnx`.
4. Add `crops/<cropname>.json` KB file with the same disease key names.
