"""
Shared SQLite connection helper for the farming project.

All database access goes through get_db() so the connection string lives in
exactly one place and callers never repeat sqlite3.connect(DB_PATH) boilerplate.

Usage:
    with get_db() as con:
        con.execute(...)
        # commit + close happen automatically on exit
"""

import sqlite3
from contextlib import contextmanager

from config import DB_PATH


@contextmanager
def get_db():
    """
    Yield an open SQLite connection, commit on clean exit, always close.
    On exception the transaction is rolled back (sqlite3 default behaviour).
    """
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row   # rows accessible by column name
    try:
        yield con
        con.commit()
    finally:
        con.close()
