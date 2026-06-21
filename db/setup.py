"""
Database initialisation — creates all tables on first run.

Called once at server startup (main.py: db_init()).
Uses WAL journal mode for better concurrent read performance.

Tables:
  analyses     — every /api/analyse request result (crop, location, image, advisory JSON)
  weather_cache — Open-Meteo responses keyed by location string (TTL: 6 h)
  crop_plots    — registered farm plots with coordinates and planting date
"""

import sqlite3
from config import DB_PATH


def init() -> None:
    """Create all tables if they don't exist. Safe to call on every startup (IF NOT EXISTS)."""
    con = sqlite3.connect(DB_PATH)
    con.executescript("""
        PRAGMA journal_mode = WAL;

        CREATE TABLE IF NOT EXISTS analyses (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at   TEXT    NOT NULL,
            crop         TEXT    NOT NULL,
            location     TEXT    DEFAULT '',
            image_path   TEXT    DEFAULT '',
            visual_diag  TEXT    DEFAULT '',
            result_json  TEXT    NOT NULL,
            modules_json TEXT    DEFAULT '[]'
        );

        CREATE TABLE IF NOT EXISTS weather_cache (
            location   TEXT PRIMARY KEY,
            fetched_at TEXT NOT NULL,
            data_json  TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS crop_plots (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at   TEXT    NOT NULL,
            crop         TEXT    NOT NULL,
            location     TEXT    NOT NULL,
            planted_at   TEXT    NOT NULL,
            lat          REAL,
            lon          REAL,
            notes        TEXT    DEFAULT '',
            history_json TEXT    DEFAULT NULL
        );
    """)
    con.commit()
    con.close()
