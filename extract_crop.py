"""
Interactive Crop Field Extractor
---------------------------------
Run this script, click on any crop field in the window,
and it will save that segment as a separate PNG file.

Press  Q  to quit.
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import sys
import cv2
import numpy as np
import torch
from pathlib import Path

IMAGE_PATH  = r"d:\she leads hackathon\Screenshot 2026-03-06 023425.png"
SAM_WEIGHTS = r"d:\she leads hackathon\sam_vit_b.pth"
OUTPUT_DIR  = r"d:\she leads hackathon\extracted_crops_new"

# ── Load image ────────────────────────────────────────────────────────────────
img_bgr = cv2.imread(IMAGE_PATH)
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
h, w    = img_bgr.shape[:2]
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Load SAM ──────────────────────────────────────────────────────────────────
print("Loading SAM model…")
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
sam = sam_model_registry["vit_b"](checkpoint=SAM_WEIGHTS)
sam.to("cuda" if torch.cuda.is_available() else "cpu")

generator = SamAutomaticMaskGenerator(
    model=sam,
    points_per_side=32,
    pred_iou_thresh=0.88,
    stability_score_thresh=0.95,
    min_mask_region_area=1000,
)
print("Segmenting image… (may take ~30 s on CPU)")
masks = generator.generate(img_rgb)
print(f"  → {len(masks)} segments found")

# Build a label map: sort LARGEST first so smaller (more specific) masks overwrite them
sorted_masks = sorted(enumerate(masks), key=lambda x: x[1]['area'], reverse=True)
label_map = np.full((h, w), -1, dtype=np.int32)
for idx, m in sorted_masks:
    label_map[m["segmentation"]] = idx

# ── Build the display image (all borders drawn) ───────────────────────────────
display = img_bgr.copy()
for m in masks:
    contours, _ = cv2.findContours(
        m["segmentation"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(display, contours, -1, (0, 255, 0), 1)

save_counter = [0]   # mutable for closure

# ── Mouse callback ────────────────────────────────────────────────────────────
def on_click(event, x, y, flags, param):
    if event != cv2.EVENT_LBUTTONDOWN:
        return

    seg_idx = label_map[y, x]
    if seg_idx == -1:
        print(f"Click ({x},{y}) → no segment found here")
        return

    mask_bool = masks[seg_idx]["segmentation"]   # bool H×W

    # ── 1. Masked original image (transparent outside the crop) ──
    rgba = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = (mask_bool * 255).astype(np.uint8)

    # ── 2. Tight bounding box crop ───────────────────────────────
    ys, xs = np.where(mask_bool)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    cropped_rgba = rgba[y0:y1+1, x0:x1+1]

    # ── 3. Save ───────────────────────────────────────────────────
    save_counter[0] += 1
    out_path = os.path.join(OUTPUT_DIR, f"crop_segment_{save_counter[0]:02d}.png")
    cv2.imwrite(out_path, cropped_rgba)
    print(f"✔ Saved segment {seg_idx}  →  {out_path}  ({x1-x0}×{y1-y0} px)")

    # ── 4. Highlight on display ───────────────────────────────────
    highlight = display.copy()
    highlight[mask_bool] = (highlight[mask_bool] * 0.4 + np.array([0, 120, 255]) * 0.6).astype(np.uint8)
    contours, _ = cv2.findContours(
        mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(highlight, contours, -1, (0, 200, 255), 3)
    cv2.imshow("Crop Selector  [click a field | Q to quit]", highlight)

# ── Window ────────────────────────────────────────────────────────────────────
win = "Crop Selector  [click a field | Q to quit]"
cv2.namedWindow(win, cv2.WINDOW_NORMAL)
cv2.resizeWindow(win, min(w, 1400), min(h, 700))
cv2.setMouseCallback(win, on_click)
cv2.imshow(win, display)

print("\n=== Click on any crop field to extract it. Press Q to quit. ===\n")

while True:
    key = cv2.waitKey(20) & 0xFF
    if key == ord('q') or key == 27:
        break

cv2.destroyAllWindows()
print(f"\nDone. {save_counter[0]} crop(s) saved to: {OUTPUT_DIR}")
