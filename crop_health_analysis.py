"""
Crop Health Analysis using Segment-Anything Model (SAM) + VARI index.
- Uses SAM to auto-segment every crop field in the image.
- Calculates VARI = (Green - Red) / (Green + Red - Blue) for each segment.
- Outputs a colorized health-map overlay (green=healthy, red=stressed).
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import sys
import cv2
import numpy as np
import torch
from pathlib import Path

# --- Paths ---------------------------------------------------------------
IMAGE_PATH   = r"d:\she leads hackathon\Screenshot 2026-03-06 023425.png"
OUTPUT_PATH  = r"d:\she leads hackathon\crop_health_output_new.png"
SAM_WEIGHTS  = r"d:\she leads hackathon\sam_vit_b.pth"
# -------------------------------------------------------------------------

def load_sam(weights_path: str):
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
    print("Loading SAM model...")
    sam = sam_model_registry["vit_b"](checkpoint=weights_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam.to(device)
    print(f"  → running on {device}")
    return SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=32,          # density of prompt points
        pred_iou_thresh=0.88,
        stability_score_thresh=0.95,
        min_mask_region_area=1000,   # ignore tiny fragments (<1000 px)
    )

def vari(rgb: np.ndarray) -> np.ndarray:
    """VARI = (G - R) / (G + R - B), clipped to [-1, 1]."""
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    denom = g + r - b
    denom[denom == 0] = 1e-6
    v = (g - r) / denom
    return np.clip(v, -1.0, 1.0)

def vari_to_color(vari_val: float) -> tuple:
    """Map VARI scalar (−1 … 1) to a BGR color for visualisation."""
    # Red (stressed) → Yellow → Green (healthy)
    t = (vari_val + 1.0) / 2.0          # 0 … 1
    r = int(255 * (1.0 - t))
    g = int(255 * t)
    return (0, g, r)                     # BGR

def main():
    # 1. Load image
    img_bgr = cv2.imread(IMAGE_PATH)
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot open {IMAGE_PATH}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_bgr.shape[:2]
    print(f"Image: {w}×{h} px")

    # 2. Segment with SAM
    generator = load_sam(SAM_WEIGHTS)
    print("Segmenting image (this may take ~30 s on CPU)…")
    masks = generator.generate(img_rgb)
    print(f"  → {len(masks)} segments found")

    # 3. Compute VARI map over full image
    vari_map = vari(img_rgb)

    # 4. Build output: original image + coloured health overlay + labels
    overlay  = img_bgr.copy()
    label_im = img_bgr.copy()

    segment_stats = []
    for i, m in enumerate(masks):
        seg_mask = m["segmentation"]           # bool H×W
        area    = int(seg_mask.sum())

        # Compute mean VARI inside this segment
        seg_vari_vals = vari_map[seg_mask]
        mean_vari = float(seg_vari_vals.mean())

        segment_stats.append({
            "id":        i,
            "area_px":   area,
            "mean_vari": round(mean_vari, 4),
        })

        # Paint the segment with a health colour (semi-transparent)
        color = vari_to_color(mean_vari)  # BGR

        colored_layer = np.zeros_like(img_bgr)
        colored_layer[seg_mask] = color
        cv2.addWeighted(colored_layer, 0.45, overlay, 1.0, 0, overlay)

        # Draw border
        contours, _ = cv2.findContours(
            seg_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, contours, -1, color, 2)

        # Draw VARI label at centroid
        ys, xs = np.where(seg_mask)
        cx, cy = int(xs.mean()), int(ys.mean())
        label = f"{mean_vari:+.2f}"
        cv2.putText(overlay, label, (cx - 18, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    # 5. Add legend bar
    bar_h, bar_w = 30, 300
    legend_x, legend_y = 20, h - 55
    for px in range(bar_w):
        t = px / bar_w
        col = (0, int(255 * t), int(255 * (1 - t)))
        cv2.rectangle(overlay, (legend_x + px, legend_y),
                      (legend_x + px + 1, legend_y + bar_h), col, -1)
    cv2.putText(overlay, "VARI: -1 (stressed)", (legend_x, legend_y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(overlay, "+1 (healthy)", (legend_x + bar_w - 100, legend_y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1, cv2.LINE_AA)

    # 6. Save
    cv2.imwrite(OUTPUT_PATH, overlay)
    print(f"\n✔ Health map saved → {OUTPUT_PATH}")

    # 7. Print segment summary
    segment_stats.sort(key=lambda x: x["mean_vari"], reverse=True)
    print("\n── Top segments by VARI (health) ──")
    print(f"{'Rank':<6} {'Area(px)':<12} {'Mean VARI':<12} {'Health'}")
    print("-" * 45)
    for rank, s in enumerate(segment_stats[:15], 1):
        health = "Healthy ✓" if s["mean_vari"] > 0.1 else \
                 "Moderate" if s["mean_vari"] > -0.1 else "Stressed ✗"
        print(f"{rank:<6} {s['area_px']:<12} {s['mean_vari']:<12} {health}")

if __name__ == "__main__":
    main()
