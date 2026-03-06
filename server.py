"""
CropVision FastAPI Backend Server
===================================
Endpoints:
  POST /analyse        → full pipeline (upload image, optional lat/lon)
  GET  /health         → liveness check
  GET  /results/{id}   → fetch a previous result
  GET  /results/{id}/overview.png  → serve the overview image

Run:
  pip install fastapi uvicorn python-multipart
  uvicorn server:app --host 0.0.0.0 --port 8000
"""
import os
import uuid
import json
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

from cropvision import analyse_image

# ── Config ────────────────────────────────────────────────────────────────────
SAM_WEIGHTS  = Path(__file__).parent / "sam_vit_b.pth"
RESULTS_DIR  = Path(__file__).parent / "analysis_results"
RESULTS_DIR.mkdir(exist_ok=True)

app = FastAPI(
    title="CropVision API",
    description="Segment aerial crop images, compute health indices, and return per-field analysis.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory result index ────────────────────────────────────────────────────
_results: dict = {}


@app.get("/health")
def health():
    return {"status": "ok", "model": str(SAM_WEIGHTS.name)}


@app.post("/analyse")
async def analyse(
    image: UploadFile = File(..., description="Aerial crop image (PNG/JPG)"),
    lat:   Optional[float] = Form(None, description="Latitude of field centre"),
    lon:   Optional[float] = Form(None, description="Longitude of field centre"),
    save_reports: bool = Form(True, description="Generate & save per-segment PNG reports"),
):
    """
    Upload an aerial image and receive per-crop health analysis.

    - Segments the image with SAM
    - Computes VARI, ExG, GRRI for each crop field
    - Optionally fetches real soil (SoilGrids) and weather (Open-Meteo) data
    - Saves annotated overview + per-segment reports
    """
    job_id     = str(uuid.uuid4())[:8]
    job_dir    = RESULTS_DIR / job_id
    job_dir.mkdir()

    # Save uploaded image
    img_path = job_dir / image.filename
    img_path.write_bytes(await image.read())

    try:
        result = analyse_image(
            image_path   = img_path,
            sam_weights  = SAM_WEIGHTS,
            output_dir   = job_dir / "reports",
            lat          = lat,
            lon          = lon,
            save_reports = save_reports,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    payload = result.to_json()
    payload["job_id"] = job_id

    # Persist to disk
    (job_dir / "result.json").write_text(json.dumps(payload, indent=2))
    _results[job_id] = payload

    return JSONResponse(content=payload)


@app.get("/results/{job_id}")
def get_result(job_id: str):
    """Retrieve a previous analysis result by job ID."""
    if job_id in _results:
        return _results[job_id]
    result_file = RESULTS_DIR / job_id / "result.json"
    if result_file.exists():
        return json.loads(result_file.read_text())
    raise HTTPException(status_code=404, detail="Job not found")


@app.get("/results/{job_id}/overview")
def get_overview(job_id: str):
    """Return the annotated overview image."""
    overview = RESULTS_DIR / job_id / "reports" / "overview.png"
    if not overview.exists():
        raise HTTPException(status_code=404, detail="Overview image not found")
    return FileResponse(str(overview), media_type="image/png")


@app.get("/results/{job_id}/segment/{seg_id}")
def get_segment_report(job_id: str, seg_id: int):
    """Return the analysis card for a specific segment."""
    seg_img = RESULTS_DIR / job_id / "reports" / f"segment_{seg_id:02d}.png"
    if not seg_img.exists():
        raise HTTPException(status_code=404, detail="Segment report not found")
    return FileResponse(str(seg_img), media_type="image/png")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
