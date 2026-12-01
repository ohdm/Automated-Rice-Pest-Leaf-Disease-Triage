"""
Tier 2 Cloud FastAPI Server for AniScan PH.

Provides:
  - Static hosting for Tier 1 Mobile PWA (`/mobile/`) and Tier 2 Outbreak Dashboard (`/dashboard`)
  - Offline batch scan ingestion (`POST /api/sync`)
  - Officer label verification (`PATCH /api/scans/{scan_id}`)
  - Closed-loop PyTorch retraining & ONNX export (`POST /api/retrain`)
  - Model Registry & OTA ONNX binary delivery (`GET /api/models/latest`, `GET /api/models/{version}/download`)

Run command (from project root):
  uvicorn server:app --app-dir tier2_cloud --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import base64
import binascii
import re
import sys
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

import database  # noqa: E402
import ml_pipeline  # noqa: E402
from database import CLASSES  # noqa: E402

SYNCED_IMAGES_DIR = PROJECT_ROOT / "data" / "synced_images"
MODELS_DIR = PROJECT_ROOT / "models"
MOBILE_DIR = PROJECT_ROOT / "tier1_mobile"
DASHBOARD_FILE = CURRENT_DIR / "dashboard.html"

SYNCED_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
MOBILE_DIR.mkdir(parents=True, exist_ok=True)

_retrain_lock = threading.Lock()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    database.init_db()
    SYNCED_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(
    title="AniScan PH — Tier 2 Cloud API",
    description="Two-Tier Rice Leaf Disease Triage System (Mobile ONNX PWA + Cloud FastAPI/PyTorch)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------


class ScanSyncItem(BaseModel):
    client_scan_id: str = Field(default_factory=lambda: f"scan_{uuid.uuid4().hex[:12]}")
    image_base64: str
    predicted_label: str
    confidence: float = Field(ge=0.0, le=1.0)
    inference_ms: Optional[float] = 0.0
    model_version: Optional[str] = "unknown"
    latitude: Optional[float] = 15.5784
    longitude: Optional[float] = 121.1113
    province: Optional[str] = "Nueva Ecija"
    created_at: Optional[str] = None


class SyncBatchRequest(BaseModel):
    scans: list[ScanSyncItem]


class VerifyScanRequest(BaseModel):
    verified_label: Optional[str] = None


class RetrainRequest(BaseModel):
    epochs: int = Field(default=3, ge=1, le=30)
    pretrained: bool = True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def enrich_scan_row(row: dict[str, Any]) -> dict[str, Any]:
    filename = Path(row["image_path"]).name
    return {
        **row,
        "image_url": f"/api/images/{filename}",
    }


def enrich_model_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        **row,
        "classes": CLASSES,
        "download_url": f"/api/models/{row['version']}/download",
    }


def decode_base64_jpeg(raw_b64: str) -> bytes:
    payload = raw_b64.strip()
    if "," in payload and payload.lower().startswith("data:"):
        payload = payload.split(",", 1)[1]
    try:
        return base64.b64decode(payload, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image payload: {exc}") from exc


# ---------------------------------------------------------------------------
# HTML & UI Routes
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
def landing_page() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AniScan PH — Multi-Tier Rice Leaf Disease Triage</title>
  <style>
    body {
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #f0fdf4;
      color: #14532d;
      margin: 0;
      padding: 40px 20px;
      display: flex;
      justify-content: center;
    }
    .card {
      max-width: 680px;
      width: 100%;
      background: #ffffff;
      border-radius: 16px;
      padding: 32px;
      box-shadow: 0 8px 24px rgba(20, 83, 45, 0.08);
      border: 1px solid #bbf7d0;
    }
    h1 { margin: 0 0 8px; font-size: 1.85rem; color: #166534; }
    p.sub { margin: 0 0 24px; color: #4b5563; line-height: 1.5; }
    .links { display: grid; gap: 14px; }
    a.btn {
      display: block;
      text-decoration: none;
      padding: 16px 20px;
      border-radius: 12px;
      font-weight: 600;
      transition: transform 0.1s ease, background 0.15s ease;
    }
    a.primary { background: #15803d; color: #ffffff; }
    a.primary:hover { background: #166534; }
    a.secondary { background: #dcfce7; color: #14532d; border: 1px solid #86efac; }
    a.secondary:hover { background: #bbf7d0; }
    a.ghost { background: #f9fafb; color: #374151; border: 1px solid #e5e7eb; }
    .desc { display: block; font-size: 0.85rem; font-weight: 400; opacity: 0.88; margin-top: 4px; }
  </style>
</head>
<body>
  <div class="card">
    <h1>AniScan PH</h1>
    <p class="sub">
      Closed-loop, offline-first Two-Tier Machine Learning System for Philippine Rice Leaf Disease Triage.
    </p>
    <div class="links">
      <a class="btn primary" href="/mobile/">
        Tier 1: Farmer Mobile PWA (/mobile/)
        <span class="desc">Offline ONNX Runtime Web triage, Tagalog agronomic advice, local queue &amp; OTA updates</span>
      </a>
      <a class="btn secondary" href="/dashboard">
        Tier 2: Cloud Outbreak Map &amp; Active Learning Dashboard (/dashboard)
        <span class="desc">Leaflet.js Philippine regional map, officer verification &amp; PyTorch ResNet18/MobileNetV3 retraining</span>
      </a>
      <a class="btn ghost" href="/docs">
        REST API Documentation (/docs)
        <span class="desc">Interactive FastAPI OpenAPI endpoints for sync, verification, and model registry</span>
      </a>
    </div>
  </div>
</body>
</html>"""


@app.get("/dashboard")
def serve_dashboard() -> FileResponse:
    if not DASHBOARD_FILE.exists():
        raise HTTPException(status_code=404, detail="dashboard.html not found")
    return FileResponse(DASHBOARD_FILE, media_type="text/html", headers={"Cache-Control": "no-cache"})


# ---------------------------------------------------------------------------
# REST API Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    active = database.get_active_model()
    scans = database.list_scans(limit=1000)
    return {
        "status": "ok",
        "classes": CLASSES,
        "active_model": active["version"] if active else None,
        "total_scans": len(scans),
    }


@app.post("/api/sync")
def sync_scans(payload: SyncBatchRequest) -> dict[str, Any]:
    inserted_count = 0
    synced_records: list[dict[str, Any]] = []

    for item in payload.scans:
        if item.predicted_label not in CLASSES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid predicted_label '{item.predicted_label}'. Expected one of {CLASSES}.",
            )

        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", item.client_scan_id)[:80] or uuid.uuid4().hex[:12]
        filename = f"{safe_id}.jpg"
        abs_img_path = SYNCED_IMAGES_DIR / filename
        rel_img_path = f"data/synced_images/{filename}"

        jpeg_bytes = decode_base64_jpeg(item.image_base64)
        if len(jpeg_bytes) < 32:
            raise HTTPException(status_code=400, detail="Decoded image payload is empty or corrupted.")

        if not abs_img_path.exists():
            abs_img_path.write_bytes(jpeg_bytes)

        row, created_new = database.insert_scan(
            {
                "client_scan_id": item.client_scan_id,
                "image_path": rel_img_path,
                "predicted_label": item.predicted_label,
                "confidence": item.confidence,
                "inference_ms": item.inference_ms,
                "model_version": item.model_version,
                "latitude": item.latitude,
                "longitude": item.longitude,
                "province": item.province,
                "created_at": item.created_at,
            }
        )
        if created_new:
            inserted_count += 1
        synced_records.append(enrich_scan_row(row))

    return {
        "status": "ok",
        "received": len(payload.scans),
        "inserted": inserted_count,
        "scans": synced_records,
    }


@app.get("/api/scans")
def get_scans(limit: int = 200) -> dict[str, Any]:
    rows = database.list_scans(limit=max(1, min(limit, 1000)))
    return {
        "scans": [enrich_scan_row(r) for r in rows],
    }


@app.get("/api/images/{filename}")
def get_scan_image(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    target = SYNCED_IMAGES_DIR / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Scan image not found")
    return FileResponse(target, media_type="image/jpeg")


@app.patch("/api/scans/{scan_id}")
def verify_scan(scan_id: int, payload: VerifyScanRequest) -> dict[str, Any]:
    label = payload.verified_label
    if label is not None:
        label = label.strip()
        if label == "":
            label = None
        elif label not in CLASSES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid verified_label '{label}'. Must be one of {CLASSES} or null.",
            )

    updated = database.update_verified_label(scan_id=scan_id, verified_label=label)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Scan id {scan_id} not found")
    return {
        "status": "ok",
        "scan": enrich_scan_row(updated),
    }


@app.post("/api/retrain")
def trigger_retrain(payload: Optional[RetrainRequest] = Body(default=None)) -> dict[str, Any]:
    if not _retrain_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="A model retraining job is already running.")

    try:
        req = payload or RetrainRequest()
        try:
            result = ml_pipeline.run_training_pipeline(
                epochs=req.epochs,
                pretrained=req.pretrained,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "status": "ok",
            "model": enrich_model_row(result["model"]),
            "dataset_stats": result["dataset_stats"],
        }
    finally:
        _retrain_lock.release()


@app.get("/api/models")
def get_models() -> dict[str, Any]:
    models_list = database.list_models()
    return {
        "models": [enrich_model_row(m) for m in models_list],
    }


@app.get("/api/models/latest")
def get_latest_model() -> dict[str, Any]:
    active = database.get_active_model()
    if not active:
        raise HTTPException(
            status_code=404,
            detail="No trained model registered yet. Run `python tier2_cloud/ml_pipeline.py` or click Retrain on /dashboard.",
        )

    onnx_path = PROJECT_ROOT / active["mobile_onnx_path"]
    if not onnx_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Registered ONNX artifact missing on disk: {active['mobile_onnx_path']}",
        )
    return enrich_model_row(active)


@app.get("/api/models/{version}/download")
def download_mobile_onnx(version: str) -> FileResponse:
    record = database.get_model_by_version(version)
    if not record:
        raise HTTPException(status_code=404, detail=f"Model version '{version}' not found")

    onnx_path = PROJECT_ROOT / record["mobile_onnx_path"]
    if not onnx_path.exists():
        raise HTTPException(status_code=404, detail=f"ONNX file missing for version '{version}'")

    return FileResponse(
        path=onnx_path,
        media_type="application/octet-stream",
        filename=f"mobile_mobilenetv3_{version}.onnx",
        headers={"Cache-Control": "no-store"},
    )


# Mount Tier 1 Mobile PWA static directory last so API routes take priority
app.mount("/mobile", StaticFiles(directory=str(MOBILE_DIR), html=True), name="mobile")
