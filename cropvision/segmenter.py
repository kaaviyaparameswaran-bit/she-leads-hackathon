"""
Segmenter – wraps SAM's SamAutomaticMaskGenerator
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import numpy as np
import torch
from pathlib import Path
from typing import List, Dict, Any


class Segmenter:
    """
    Load SAM once and reuse it for multiple images.

    Parameters
    ----------
    weights_path : str | Path
        Path to the SAM checkpoint file (sam_vit_b_01ec64.pth etc.)
    model_type   : str
        One of 'vit_b', 'vit_l', 'vit_h'  (must match the checkpoint)
    points_per_side : int
        Grid density for automatic mask generation (higher = more segments)
    min_area_px  : int
        Ignore segments smaller than this many pixels
    """

    def __init__(
        self,
        weights_path: str | Path,
        model_type: str = "vit_b",
        points_per_side: int = 32,
        min_area_px: int = 1000,
    ):
        from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        sam = sam_model_registry[model_type](checkpoint=str(weights_path))
        sam.to(self.device)

        self._generator = SamAutomaticMaskGenerator(
            model=sam,
            points_per_side=points_per_side,
            pred_iou_thresh=0.88,
            stability_score_thresh=0.95,
            min_mask_region_area=min_area_px,
        )
        print(f"[Segmenter] Loaded {model_type} on {self.device}")

    def segment(self, image_rgb: np.ndarray) -> List[Dict[str, Any]]:
        """
        Run SAM on an RGB image.

        Returns a list of raw SAM mask dicts, each containing:
          'segmentation' : bool H×W mask
          'area'         : pixel area
          'bbox'         : [x,y,w,h]
          'predicted_iou': float
        """
        masks = self._generator.generate(image_rgb)
        # Sort so smaller (more specific) masks come last → they win in rendering
        masks.sort(key=lambda m: m["area"], reverse=True)
        print(f"[Segmenter] Found {len(masks)} segments")
        return masks
