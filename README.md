# CropVision

Analyse large aerial field images, detect every crop boundary, and compute per-field health reports.

## What it does
1. **Segment** — Uses Meta's Segment-Anything (SAM) to detect every crop field as a mask
2. **Analyse** — Computes VARI, ExG, GRRI spectral indices per field from RGB pixels
3. **Enrich** — Fetches real soil data (SoilGrids) and weather data (Open-Meteo) for the area
4. **Report** — Saves an annotated overview image + per-segment analysis cards

---

## Quick Start (Python)

```python
from cropvision import analyse_image

result = analyse_image(
    image_path   = "field.png",
    sam_weights  = "sam_vit_b.pth",
    output_dir   = "results/",
    lat = 20.59, lon = 78.96,   # optional — for real soil + weather data
)

print(result.n_segments)         # how many crop fields found
print(result.summary[0])         # health metrics for field #0
print(result.soil_data)          # SoilGrids: pH, N, Clay
print(result.weather_data)       # Open-Meteo: rainfall 7d, soil moisture
```

---

## REST API Server

```bash
# Install
pip install fastapi uvicorn python-multipart

# Run
uvicorn server:app --host 0.0.0.0 --port 8000
```

### Endpoints

| Method | URL | Description |
|--------|-----|-------------|
| `GET`  | `/health` | Liveness check |
| `POST` | `/analyse` | Upload image → full analysis JSON |
| `GET`  | `/results/{job_id}` | Fetch previous result |
| `GET`  | `/results/{job_id}/overview` | Annotated overview PNG |
| `GET`  | `/results/{job_id}/segment/{n}` | Per-segment report PNG |

### Example curl

```bash
curl -X POST http://localhost:8000/analyse \
  -F "image=@field.png" \
  -F "lat=20.5937" \
  -F "lon=78.9629"
```

Response:
```json
{
  "job_id": "a1b2c3d4",
  "n_segments": 47,
  "segments": [
    {
      "id": 0,
      "area_px": 12500,
      "vari": { "mean": -0.072, "label": "Stressed", "healthy_pct": 4.2 },
      "exg":  { "mean": 0.031, "dense_pct": 18.0 },
      "grri": { "mean": 0.94, "label": "Low" },
      "water_status": "Mild Deficit"
    }
  ],
  "soil_data":    { "phh2o_0-5cm": 7.3, "nitrogen_0-5cm": 12.7, "clay_0-5cm": 42.2 },
  "weather_data": { "precip_7d_mm": 0.0, "soil_moisture_avg": 0.2458, "irrigation_need": "High" }
}
```

---

## Individual Scripts (standalone)

| Script | What it does |
|--------|--------------|
| `crop_health_analysis.py` | Full-image VARI overlay map |
| `extract_crop.py` | Click-to-extract interactive segmenter |
| `analyse_crops.py` | Batch VARI analysis of extracted PNGs |
| `vari_single.py "img.png"` | Quick VARI report on a single crop image |
| `crop_reporter.py "img.png" --lat X --lon Y` | Full 8-panel report with API data |

---

## Spectral Indices Used

| Index | Formula | Tells you |
|-------|---------|-----------|
| VARI | (G−R)/(G+R−B) | Vegetation health, water content |
| ExG  | 2g−r−b (normalised) | Biomass / leaf density |
| GRRI | G / R | Chlorophyll / Nitrogen proxy |

> **Note:** True NDVI requires a Near-Infrared band. These RGB indices provide equivalent insight from standard cameras.
