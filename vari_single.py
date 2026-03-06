"""
Direct VARI analysis on a single crop image.
Usage: python vari_single.py "path\to\image.png"
"""
import matplotlib
matplotlib.use('Agg')
import sys
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

image_path = sys.argv[1] if len(sys.argv) > 1 else r"D:\she leads hackathon\Screenshot 2026-03-06 025920.png"
img_name   = Path(image_path).stem
output_path = str(Path(image_path).parent / f"{img_name}_vari_result.png")

# Load image
bgr = cv2.imread(image_path)
if bgr is None:
    print(f"ERROR: Could not open {image_path}")
    sys.exit(1)

rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
r = rgb[:,:,0].astype(np.float32)
g = rgb[:,:,1].astype(np.float32)
b = rgb[:,:,2].astype(np.float32)

# VARI
denom = g + r - b
denom[denom == 0] = 1e-6
vari = np.clip((g - r) / denom, -1.0, 1.0)

mean_vari    = float(vari.mean())
std_vari     = float(vari.std())
healthy_pct  = float((vari > 0.05).sum() / vari.size * 100)
stressed_pct = float((vari < -0.05).sum() / vari.size * 100)

def health_label(v):
    if v > 0.15:  return "[++] Very Healthy"
    if v > 0.05:  return "[+]  Healthy"
    if v > -0.05: return "[~]  Moderate"
    if v > -0.15: return "[-]  Stressed"
    return               "[--] Very Stressed"

# --- Plot ---
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.patch.set_facecolor("#1a1a2e")

axes[0].imshow(rgb)
axes[0].set_title("Original Crop", color="white", fontsize=12, fontweight="bold")
axes[0].axis("off")

im = axes[1].imshow(vari, cmap="RdYlGn", vmin=-0.5, vmax=0.5)
cb = plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
cb.ax.yaxis.set_tick_params(color="white")
plt.setp(cb.ax.yaxis.get_ticklabels(), color="white")
axes[1].set_title("VARI Health Map", color="white", fontsize=12, fontweight="bold")
axes[1].axis("off")

axes[2].set_facecolor("#16213e")
axes[2].hist(vari.flatten(), bins=60, color="#00d4aa", alpha=0.85, edgecolor="none")
axes[2].axvline(mean_vari, color="#ff6b6b", linewidth=2, label=f"Mean: {mean_vari:+.3f}")
axes[2].axvline(0, color="white", linewidth=1, linestyle="--", alpha=0.5)
axes[2].set_xlabel("VARI", color="white")
axes[2].set_ylabel("Pixel count", color="white")
axes[2].tick_params(colors="white")
axes[2].set_title("VARI Distribution", color="white", fontsize=12, fontweight="bold")
axes[2].legend(facecolor="#16213e", labelcolor="white")
for spine in axes[2].spines.values():
    spine.set_edgecolor("#444")

fig.suptitle(
    f"{img_name}  |  {health_label(mean_vari)}  |  VARI = {mean_vari:+.3f}  |  "
    f"Healthy: {healthy_pct:.0f}%  Stressed: {stressed_pct:.0f}%",
    color="white", fontsize=13, fontweight="bold"
)

plt.tight_layout()
plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="#1a1a2e")
plt.close()

print(f"\n  VARI Mean    : {mean_vari:+.4f}")
print(f"  Std Dev      : {std_vari:.4f}")
print(f"  Healthy px   : {healthy_pct:.1f}%")
print(f"  Stressed px  : {stressed_pct:.1f}%")
print(f"  Health       : {health_label(mean_vari)}")
print(f"\nSaved -> {output_path}")
