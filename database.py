"""Incident log — SQLite."""
import sqlite3

DB_PATH = "incidents.db"


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS incidents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                time TEXT,
                location TEXT,
                confidence REAL,
                clip_range TEXT
            )"""
        )


def save_incident(incident):
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO incidents (time, location, confidence, clip_range) VALUES (?, ?, ?, ?)",
            (
                incident.get("time"),
                incident.get("location"),
                incident.get("confidence"),
                incident.get("clip_range"),
            ),
        )
