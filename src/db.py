"""SQLite back-end for the appointment diary.

Tables
------
``appointments``  the confirmed bookings (the write target)
``slots``         the available diary (the read target)

The write is only ever performed through :func:`book_slot` with
``confirmed=True``; otherwise it returns error ``E-100`` (the confirmation
gate required by the problem statement).
"""
from __future__ import annotations

import hashlib
import sqlite3
from datetime import datetime

from . import config

DOCTORS = ["DR-101", "DR-102", "DR-103", "DR-104", "DR-105", "DR-106"]
SLOT_CODES = ["SLOT-AM", "SLOT-PM", "SLOT-EVE"]


def connect():
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(force: bool = False):
    config.DB_DIR.mkdir(parents=True, exist_ok=True)
    conn = connect()
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS appointments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ref TEXT UNIQUE, user TEXT, doctor TEXT, slot TEXT, date TEXT,
            mode TEXT, insurance TEXT, fee INTEGER, status TEXT,
            created_at TEXT
        );
        CREATE TABLE IF NOT EXISTS slots (
            doctor TEXT, date TEXT, slot_code TEXT, available INTEGER,
            PRIMARY KEY (doctor, date, slot_code)
        );
        """
    )
    if force:
        cur.execute("DELETE FROM slots")
    cur.execute("SELECT COUNT(*) AS n FROM slots")
    if cur.fetchone()["n"] == 0:
        _seed_slots(cur)
    conn.commit()
    conn.close()


def _seed_slots(cur):
    # A rolling window of the next 14 days.
    from datetime import timedelta
    today = datetime.now().date()
    for d in range(0, 14):
        day = (today + timedelta(days=d)).isoformat()
        for doc in DOCTORS:
            for code in SLOT_CODES:
                # make some slots unavailable deterministically
                h = int(hashlib.md5(f"{doc}{day}{code}".encode()).hexdigest(), 16)
                avail = 0 if h % 7 == 0 else 1
                cur.execute(
                    "INSERT OR REPLACE INTO slots VALUES (?,?,?,?)",
                    (doc, day, code, avail))


def next_ref(cur) -> str:
    cur.execute("SELECT COUNT(*) AS n FROM appointments")
    return f"APT-{1001 + cur.fetchone()['n']}"


def get_slots(doctor: str, date: str | None = None, conn=None):
    own = conn is None
    conn = conn or connect()
    cur = conn.cursor()
    if date:
        cur.execute("SELECT * FROM slots WHERE doctor=? AND date=? ORDER BY slot_code",
                    (doctor, date))
    else:
        cur.execute("SELECT * FROM slots WHERE doctor=? ORDER BY date, slot_code",
                    (doctor,))
    rows = [dict(r) for r in cur.fetchall()]
    if own:
        conn.close()
    return rows


def book_slot(user, doctor, slot, date, mode="in_person", insurance="self-pay",
              fee=450, confirmed=False, conn=None):
    """Write a booking.  Refuses unless ``confirmed`` is True (gate)."""
    if not confirmed:
        return {"error": "E-100",
                "message": "booking not confirmed by the patient"}
    own = conn is None
    conn = conn or connect()
    cur = conn.cursor()
    cur.execute("SELECT available FROM slots WHERE doctor=? AND date=? AND slot_code=?",
                (doctor, date, slot))
    row = cur.fetchone()
    if row is None or row["available"] == 0:
        if own:
            conn.close()
        return {"error": "E-101", "message": "slot already taken or not offered"}
    ref = next_ref(cur)
    cur.execute(
        "INSERT INTO appointments (ref, user, doctor, slot, date, mode, insurance,"
        " fee, status, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (ref, user, doctor, slot, date, mode, insurance, fee, "confirmed",
         datetime.now().astimezone().isoformat()))
    cur.execute("UPDATE slots SET available=0 WHERE doctor=? AND date=? AND slot_code=?",
                (doctor, date, slot))
    conn.commit()
    if own:
        conn.close()
    return {"ok": True, "ref": ref, "doctor": doctor, "slot": slot, "date": date,
            "fee": fee}


def get_appointments(user, conn=None):
    own = conn is None
    conn = conn or connect()
    cur = conn.cursor()
    cur.execute("SELECT * FROM appointments WHERE user=? ORDER BY created_at", (user,))
    rows = [dict(r) for r in cur.fetchall()]
    if own:
        conn.close()
    return rows


def get_appointment_by_ref(ref, conn=None):
    own = conn is None
    conn = conn or connect()
    cur = conn.cursor()
    cur.execute("SELECT * FROM appointments WHERE ref=?", (ref,))
    row = cur.fetchone()
    if own:
        conn.close()
    return dict(row) if row else None
