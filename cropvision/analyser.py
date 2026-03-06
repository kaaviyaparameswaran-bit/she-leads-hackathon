"""
Analyser – computes RGB-based spectral indices + optional API enrichment
"""
import numpy as np
import json
from typing import Optional


class Analyser:
    """
    Compute per-segment health metrics from an RGB image.
    Optionally fetch real soil and weather data from free APIs.

    Indices computed
    ----------------
    VARI  – Vegetation / water health proxy  (Green-Red)/(Green+Red-Blue)
    ExG   – Excess Green / biomass density   2g_n - r_n - b_n
    GRRI  – Green-Red Ratio index (N/chlorophyll proxy)  G / R
    """

    # ── Static index computation ──────────────────────────────────────────────
    @staticmethod
    def _safe_divide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        b = b.copy().astype(np.float32)
        b[b == 0] = 1e-6
        return a / b

    @staticmethod
    def compute_vari(rgb: np.ndarray) -> np.ndarray:
        r, g, b = rgb[:,:,0].astype(np.float32), rgb[:,:,1].astype(np.float32), rgb[:,:,2].astype(np.float32)
        return np.clip(Analyser._safe_divide(g - r, g + r - b), -1.0, 1.0)

    @staticmethod
    def compute_exg(rgb: np.ndarray) -> np.ndarray:
        r, g, b = rgb[:,:,0].astype(np.float32), rgb[:,:,1].astype(np.float32), rgb[:,:,2].astype(np.float32)
        total = np.clip(r + g + b, 1e-6, None)
        r_n, g_n, b_n = r/total, g/total, b/total
        return np.clip(2*g_n - r_n - b_n, -1.0, 1.0)

    @staticmethod
    def compute_grri(rgb: np.ndarray) -> np.ndarray:
        r = np.clip(rgb[:,:,0].astype(np.float32), 1e-6, None)
        g = rgb[:,:,1].astype(np.float32)
        return np.clip(g / r, 0.0, 3.0)

    # ── Per-segment stats ─────────────────────────────────────────────────────
    def analyse_segment(
        self,
        image_rgb: np.ndarray,
        mask: np.ndarray,              # bool H×W
    ) -> dict:
        """Return a dict of health metrics for the pixels inside `mask`."""
        ys, xs = np.where(mask)
        if len(ys) == 0:
            return {}

        vari_map = self.compute_vari(image_rgb)
        exg_map  = self.compute_exg(image_rgb)
        grri_map = self.compute_grri(image_rgb)

        vari_vals = vari_map[mask]
        exg_vals  = exg_map[mask]
        grri_vals = grri_map[mask]

        mean_vari = float(vari_vals.mean())

        return {
            # bounding box
            "bbox": {
                "x0": int(xs.min()), "y0": int(ys.min()),
                "x1": int(xs.max()), "y1": int(ys.max()),
            },
            "centroid": {
                "x": int(xs.mean()), "y": int(ys.mean()),
            },
            "area_px": int(mask.sum()),
            # vegetation health
            "vari": {
                "mean":         round(mean_vari, 4),
                "std":          round(float(vari_vals.std()), 4),
                "healthy_pct":  round(float((vari_vals > 0.05).sum() / len(vari_vals) * 100), 1),
                "stressed_pct": round(float((vari_vals < -0.05).sum() / len(vari_vals) * 100), 1),
                "label":        self._vari_label(mean_vari),
            },
            # biomass
            "exg": {
                "mean":  round(float(exg_vals.mean()), 4),
                "dense_pct": round(float((exg_vals > 0.1).sum() / len(exg_vals) * 100), 1),
            },
            # nitrogen / chlorophyll proxy
            "grri": {
                "mean":  round(float(grri_vals.mean()), 4),
                "label": self._grri_label(float(grri_vals.mean())),
            },
            "water_status": self._water_status(mean_vari),
        }

    # ── Label helpers ─────────────────────────────────────────────────────────
    @staticmethod
    def _vari_label(v: float) -> str:
        if v > 0.15:  return "Very Healthy"
        if v > 0.05:  return "Healthy"
        if v > -0.05: return "Moderate"
        if v > -0.15: return "Stressed"
        return               "Very Stressed"

    @staticmethod
    def _grri_label(v: float) -> str:
        if v > 1.3:  return "High (N-rich)"
        if v > 1.0:  return "Adequate"
        if v > 0.8:  return "Low"
        return              "Deficient"

    @staticmethod
    def _water_status(v: float) -> str:
        if v > 0.15: return "Well Irrigated"
        if v > 0.0:  return "Adequate"
        if v > -0.1: return "Mild Deficit"
        return              "Drought Stress"

    # ── Optional: real soil + weather data via free APIs ─────────────────────
    @staticmethod
    def fetch_soil_data(lat: float, lon: float) -> Optional[dict]:
        """Fetch soil pH, Nitrogen, Clay from ISRIC SoilGrids (no API key)."""
        try:
            import requests
            url = (
                f"https://rest.isric.org/soilgrids/v2.0/properties/query"
                f"?lon={lon}&lat={lat}"
                f"&property=phh2o&property=nitrogen&property=clay"
                f"&depth=0-5cm&depth=5-15cm&value=mean"
            )
            resp = requests.get(url, timeout=15)
            if resp.status_code != 200:
                return None
            out = {}
            for layer in resp.json()["properties"]["layers"]:
                name = layer["name"]
                for d in layer["depths"]:
                    val = d["values"].get("mean")
                    if val is not None:
                        key = f"{name}_{d['label']}"
                        divisor = 10
                        out[key] = round(val / divisor, 2)
            return out
        except Exception as e:
            print(f"[Analyser] SoilGrids error: {e}")
            return None

    @staticmethod
    def fetch_weather_data(lat: float, lon: float) -> Optional[dict]:
        """Fetch 7-day precipitation + soil moisture from Open-Meteo (no API key)."""
        try:
            import requests
            url = (
                f"https://api.open-meteo.com/v1/forecast"
                f"?latitude={lat}&longitude={lon}"
                f"&daily=precipitation_sum"
                f"&hourly=soil_moisture_0_to_1cm"
                f"&past_days=7&forecast_days=0&timezone=auto"
            )
            resp = requests.get(url, timeout=15)
            if resp.status_code != 200:
                return None
            js = resp.json()
            precip = js.get("daily", {}).get("precipitation_sum", [])
            sm     = js.get("hourly", {}).get("soil_moisture_0_to_1cm", [])
            valid_sm = [s for s in sm if s is not None]
            return {
                "precip_7d_mm":     round(sum(p for p in precip if p is not None), 2),
                "soil_moisture_avg": round(sum(valid_sm) / len(valid_sm), 4) if valid_sm else None,
                "irrigation_need":  "High" if sum(p or 0 for p in precip) < 20 else "Low",
            }
        except Exception as e:
            print(f"[Analyser] Open-Meteo error: {e}")
            return None
