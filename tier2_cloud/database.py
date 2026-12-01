"""
SQLite persistence layer for AniScan PH (Tier 2 Cloud).
Manages:
  1. `scans`          — Field leaf scans synced from Tier 1 Mobile PWA + officer verifications.
  2. `model_registry` — Versioned Cloud (ResNet18) and Mobile (MobileNetV3-Small ONNX) artifacts.
"""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DB_PATH = DATA_DIR / "rice_triage.db"

# Fixed alphabetical 4-class order shared across Tier 1 and Tier 2
CLASSES = [
    "Bacterial_Leaf_Blight",
    "Brown_Spot",
    "Healthy",
    "Rice_Blast",
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_connection(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Create the `scans` and `model_registry` tables if they do not exist."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                client_scan_id TEXT UNIQUE,
                image_path TEXT NOT NULL,
                predicted_label TEXT NOT NULL,
                verified_label TEXT,
                confidence REAL NOT NULL,
                inference_ms REAL,
                model_version TEXT,
                latitude REAL,
                longitude REAL,
                province TEXT,
                created_at TEXT NOT NULL,
                synced_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS model_registry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                version TEXT UNIQUE NOT NULL,
                cloud_arch TEXT,
                mobile_arch TEXT,
                cloud_val_acc REAL,
                mobile_val_acc REAL,
                mobile_size_kb REAL,
                num_train_samples INTEGER,
                cloud_path TEXT,
                mobile_onnx_path TEXT,
                is_active INTEGER DEFAULT 1,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.commit()


# ---------------------------------------------------------------------------
# Scans CRUD
# ---------------------------------------------------------------------------


def insert_scan(scan_data: dict[str, Any], db_path: Path = DEFAULT_DB_PATH) -> tuple[dict[str, Any], bool]:
    """
    Insert a synced mobile scan idempotently.
    Returns (scan_dict, created_new). If `client_scan_id` already exists, returns existing row.
    """
    init_db(db_path)
    client_scan_id = scan_data.get("client_scan_id")
    synced_at = utc_now_iso()
    created_at = scan_data.get("created_at") or synced_at

    with get_connection(db_path) as conn:
        if client_scan_id:
            existing = conn.execute(
                "SELECT * FROM scans WHERE client_scan_id = ?",
                (client_scan_id,),
            ).fetchone()
            if existing:
                return dict(existing), False

        cursor = conn.execute(
            """
            INSERT INTO scans (
                client_scan_id, image_path, predicted_label, verified_label,
                confidence, inference_ms, model_version,
                latitude, longitude, province, created_at, synced_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                client_scan_id,
                scan_data["image_path"],
                scan_data["predicted_label"],
                scan_data.get("verified_label"),
                float(scan_data["confidence"]),
                float(scan_data.get("inference_ms") or 0.0),
                scan_data.get("model_version") or "unknown",
                scan_data.get("latitude"),
                scan_data.get("longitude"),
                scan_data.get("province") or "Unknown",
                created_at,
                synced_at,
            ),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM scans WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return dict(row), True


def list_scans(limit: int = 200, db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM scans ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_scan(scan_id: int, db_path: Path = DEFAULT_DB_PATH) -> Optional[dict[str, Any]]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
        return dict(row) if row else None


def update_verified_label(
    scan_id: int,
    verified_label: Optional[str],
    db_path: Path = DEFAULT_DB_PATH,
) -> Optional[dict[str, Any]]:
    """Set or clear the agricultural officer's verified ground-truth label for Active Learning."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "UPDATE scans SET verified_label = ? WHERE id = ?",
            (verified_label, scan_id),
        )
        conn.commit()
        if cursor.rowcount == 0:
            return None
        row = conn.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
        return dict(row) if row else None


def get_verified_scans(db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Fetch all synced scans that have an officer-verified label."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM scans WHERE verified_label IS NOT NULL AND verified_label != '' ORDER BY id ASC"
        ).fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Model Registry CRUD
# ---------------------------------------------------------------------------


def get_next_model_version(db_path: Path = DEFAULT_DB_PATH) -> str:
    """Compute next auto-incremented version tag: v1.0 -> v1.1 -> v1.2 ..."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT version FROM model_registry").fetchall()
        if not rows:
            return "v1.0"

        max_minor = -1
        for r in rows:
            match = re.match(r"^v1\.(\d+)$", str(r["version"]).strip())
            if match:
                max_minor = max(max_minor, int(match.group(1)))
        return f"v1.{max_minor + 1}"


def register_model(
    *,
    version: str,
    cloud_val_acc: float,
    mobile_val_acc: float,
    mobile_size_kb: float,
    num_train_samples: int,
    cloud_path: str,
    mobile_onnx_path: str,
    cloud_arch: str = "ResNet18",
    mobile_arch: str = "MobileNetV3-Small (ONNX)",
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Archive older active models and register the newly trained version as active."""
    init_db(db_path)
    created_at = utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute("UPDATE model_registry SET is_active = 0 WHERE is_active = 1")
        cursor = conn.execute(
            """
            INSERT INTO model_registry (
                version, cloud_arch, mobile_arch,
                cloud_val_acc, mobile_val_acc, mobile_size_kb,
                num_train_samples, cloud_path, mobile_onnx_path,
                is_active, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (
                version,
                cloud_arch,
                mobile_arch,
                round(float(cloud_val_acc), 2),
                round(float(mobile_val_acc), 2),
                round(float(mobile_size_kb), 2),
                int(num_train_samples),
                cloud_path,
                mobile_onnx_path,
                created_at,
            ),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM model_registry WHERE id = ?",
            (cursor.lastrowid,),
        ).fetchone()
        return dict(row)


def list_models(db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM model_registry ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]


def get_active_model(db_path: Path = DEFAULT_DB_PATH) -> Optional[dict[str, Any]]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM model_registry WHERE is_active = 1 ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None


def get_model_by_version(version: str, db_path: Path = DEFAULT_DB_PATH) -> Optional[dict[str, Any]]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM model_registry WHERE version = ?",
            (version,),
        ).fetchone()
        return dict(row) if row else None
