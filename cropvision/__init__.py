"""
CropVision Package
==================
Analyse large aerial images of farmland:
  1. Segment every crop field using SAM (Segment-Anything Model)
  2. Compute RGB health indices per segment (VARI, ExG, GRRI)
  3. Optionally enrich with SoilGrids + Open-Meteo API data
  4. Return structured JSON results (and optionally save visualisations)
"""
from .pipeline import analyse_image, AnalysisResult
from .segmenter import Segmenter
from .analyser  import Analyser
from .reporter  import Reporter

__all__ = ["analyse_image", "AnalysisResult", "Segmenter", "Analyser", "Reporter"]
__version__ = "0.1.0"
