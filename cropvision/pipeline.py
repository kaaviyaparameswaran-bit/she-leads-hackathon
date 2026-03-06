"""
Pipeline – high-level entry point for the CropVision package

Usage
-----
from cropvision import analyse_image

results = analyse_image(
    image_path  = "field.png",
    sam_weights = "sam_vit_b.pth",
    output_dir  = "results/",   # None → no images saved
    lat=20.59, lon=78.96        # optional, enables API enrichment
)

# results is an AnalysisResult dataclass:
results.summary          # list of dicts (one per segment)
results.soil_data        # dict from SoilGrids (or None)
results.weather_data     # dict from Open-Meteo (or None)
results.overview_path    # Path to annotated overview image (or None)
results.report_dir       # Path to individual segment reports (or None)
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import cv2
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Dict, Any

from .segmenter import Segmenter
from .analyser  import Analyser
from .reporter  import Reporter


@dataclass
class AnalysisResult:
    """Returned by analyse_image()."""
    image_path:    str
    n_segments:    int
    summary:       List[Dict[str, Any]]   # one dict per segment
    soil_data:     Optional[Dict]         # from SoilGrids API
    weather_data:  Optional[Dict]         # from Open-Meteo API
    overview_path: Optional[Path]
    report_dir:    Optional[Path]

    def to_json(self) -> dict:
        """Serialisable dict for API responses."""
        return {
            "image":        self.image_path,
            "n_segments":   self.n_segments,
            "segments":     self.summary,
            "soil_data":    self.soil_data,
            "weather_data": self.weather_data,
            "overview":     str(self.overview_path) if self.overview_path else None,
            "report_dir":   str(self.report_dir)    if self.report_dir    else None,
        }


# Module-level shared segmenter (loaded once per process)
_segmenter: Optional[Segmenter] = None


def _get_segmenter(weights_path: str, model_type: str = "vit_b") -> Segmenter:
    global _segmenter
    if _segmenter is None:
        _segmenter = Segmenter(weights_path, model_type=model_type)
    return _segmenter


def analyse_image(
    image_path:  str | Path,
    sam_weights: str | Path,
    output_dir:  Optional[str | Path] = None,
    lat:         Optional[float] = None,
    lon:         Optional[float] = None,
    model_type:  str = "vit_b",
    points_per_side: int = 32,
    min_area_px: int   = 1000,
    save_reports: bool = True,
) -> AnalysisResult:
    """
    Full pipeline: segment → analyse → (optionally) report.

    Parameters
    ----------
    image_path     : Path to the input aerial/field image (PNG, JPG …)
    sam_weights    : Path to the SAM checkpoint (.pth file)
    output_dir     : Where to save PNGs (None = skip saving)
    lat, lon       : GPS coordinates for real soil + weather data
    model_type     : 'vit_b' | 'vit_l' | 'vit_h'
    points_per_side: SAM grid density
    min_area_px    : Minimum segment size in pixels
    save_reports   : Whether to save per-segment images

    Returns
    -------
    AnalysisResult
    """
    # ── Load image ─────────────────────────────────────────────────────────────
    image_path = Path(image_path)
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f"Cannot open image: {image_path}")
    image_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    print(f"[Pipeline] Image: {image_rgb.shape[1]}×{image_rgb.shape[0]} px")

    # ── Segment ────────────────────────────────────────────────────────────────
    segmenter = Segmenter(
        sam_weights,
        model_type=model_type,
        points_per_side=points_per_side,
        min_area_px=min_area_px,
    )
    raw_masks = segmenter.segment(image_rgb)

    # Build priority label_map (smallest masks win)
    h, w = image_rgb.shape[:2]
    label_map = np.full((h, w), -1, dtype=np.int32)
    for idx, m in enumerate(raw_masks):          # already sorted large→small
        label_map[m["segmentation"]] = idx

    # ── Analyse each segment ───────────────────────────────────────────────────
    analyser  = Analyser()
    segments  = []
    for idx, m in enumerate(raw_masks):
        mask    = m["segmentation"]
        metrics = analyser.analyse_segment(image_rgb, mask)
        if not metrics:
            continue
        segments.append({
            "id":      idx,
            "mask":    mask,         # kept for reporter; stripped from JSON output
            "metrics": metrics,
        })

    print(f"[Pipeline] Analysed {len(segments)} segments")

    # ── Optional: enrich with real API data ────────────────────────────────────
    soil_data    = None
    weather_data = None
    if lat is not None and lon is not None:
        print(f"[Pipeline] Fetching API data for ({lat}, {lon}) …")
        soil_data    = Analyser.fetch_soil_data(lat, lon)
        weather_data = Analyser.fetch_weather_data(lat, lon)

    # ── Optional: save reports ─────────────────────────────────────────────────
    overview_path = None
    report_dir    = None
    if output_dir and save_reports:
        output_dir = Path(output_dir)
        reporter   = Reporter(output_dir)

        overview_path = reporter.save_overview(image_rgb, segments)
        print(f"[Pipeline] Overview saved: {overview_path}")

        for seg in segments:
            reporter.save_segment_report(
                image_rgb, seg["mask"], seg["metrics"], seg["id"]
            )

        if len(segments) > 1:
            reporter.save_comparison_chart(segments)

        report_dir = output_dir
        print(f"[Pipeline] Reports saved to: {report_dir}")

    # ── Build summary (strip masks for JSON) ───────────────────────────────────
    summary = [
        {"id": s["id"], **s["metrics"]}
        for s in segments
    ]

    return AnalysisResult(
        image_path    = str(image_path),
        n_segments    = len(segments),
        summary       = summary,
        soil_data     = soil_data,
        weather_data  = weather_data,
        overview_path = overview_path,
        report_dir    = report_dir,
    )
