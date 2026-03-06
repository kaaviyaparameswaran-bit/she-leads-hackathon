"""
Per-Crop VARI Health Analysis
-------------------------------
Reads all PNGs from the extracted_crops/ folder (transparent background),
computes VARI for each, saves a colour-mapped health image, and prints a summary table.

VARI = (Green - Red) / (Green + Red - Blue)   range: -1 (stressed) -> +1 (healthy)
"""
import matplotlib
matplotlib.use('Agg')   # non-interactive backend, no window needed
import os
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from matplotlib.cm import RdYlGn

INPUT_DIR  = r"d:\she leads hackathon\extracted_crops_new"
OUTPUT_DIR = r"d:\she leads hackathon\extracted_crops_new\vari_analysis"
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

def compute_vari(rgb: np.ndarray, alpha: np.ndarray) -> tuple:
    """Return VARI map and per-pixel mask (where alpha > 0)."""
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    denom = g + r - b
    denom[denom == 0] = 1e-6
    vari  = (g - r) / denom
    vari  = np.clip(vari, -1.0, 1.0)
    valid = alpha > 0                  # True where actual crop pixels are
    return vari, valid

def health_label(mean_vari: float) -> str:
    if mean_vari > 0.15:  return "[++] Very Healthy"
    if mean_vari > 0.05:  return "[+]  Healthy"
    if mean_vari > -0.05: return "[~]  Moderate"
    if mean_vari > -0.15: return "[-]  Stressed"
    return                        "[--] Very Stressed"

results = []
files   = sorted(Path(INPUT_DIR).glob("crop_segment_*.png"))

if not files:
    print(f"No extracted crop PNGs found in {INPUT_DIR}")
    print("Please run extract_crop.py first and click on fields to save segments.")
    exit()

print(f"Found {len(files)} extracted segment(s)\n")

for png_path in files:
    # Load BGRA (transparent PNG)
    bgra = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
    if bgra is None:
        print(f"  ⚠ Could not read {png_path.name}, skipping")
        continue

    # Handle images with or without alpha channel
    if bgra.ndim == 2 or bgra.shape[2] == 3:
        alpha = np.ones(bgra.shape[:2], dtype=np.uint8) * 255
        bgra  = cv2.cvtColor(bgra, cv2.COLOR_BGR2BGRA) if bgra.shape[2] == 3 else bgra
    else:
        alpha = bgra[:, :, 3]

    rgb = cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2RGB)

    vari_map, valid_mask = compute_vari(rgb, alpha)

    if valid_mask.sum() == 0:
        print(f"  ⚠ {png_path.name}: no valid pixels, skipping")
        continue

    crop_vari  = vari_map[valid_mask]
    mean_vari  = float(crop_vari.mean())
    std_vari   = float(crop_vari.std())
    healthy_pct = float((crop_vari > 0.05).sum() / len(crop_vari) * 100)
    stressed_pct= float((crop_vari < -0.05).sum() / len(crop_vari) * 100)
    area_px    = int(valid_mask.sum())

    results.append({
        "name":        png_path.stem,
        "mean_vari":   round(mean_vari, 4),
        "std_vari":    round(std_vari, 4),
        "healthy_pct": round(healthy_pct, 1),
        "stressed_pct":round(stressed_pct, 1),
        "area_px":     area_px,
        "health":      health_label(mean_vari),
    })

    # ── Build matplotlib figure: original | VARI heatmap | histogram ──────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor("#1a1a2e")

    # Panel 1: original crop
    axes[0].imshow(rgb)
    axes[0].set_title("Original Crop", color="white", fontsize=12, fontweight="bold")
    axes[0].axis("off")

    # Panel 2: VARI heat map
    vari_show = np.full_like(vari_map, np.nan)
    vari_show[valid_mask] = vari_map[valid_mask]
    im = axes[1].imshow(vari_show, cmap="RdYlGn", vmin=-0.5, vmax=0.5)
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04).ax.yaxis.set_tick_params(color="white")
    axes[1].set_title("VARI Health Map", color="white", fontsize=12, fontweight="bold")
    axes[1].axis("off")

    # Panel 3: histogram
    axes[2].set_facecolor("#16213e")
    axes[2].hist(crop_vari, bins=50, color="#00d4aa", alpha=0.85, edgecolor="none")
    axes[2].axvline(mean_vari, color="#ff6b6b", linewidth=2, label=f"Mean: {mean_vari:+.3f}")
    axes[2].axvline(0, color="white", linewidth=1, linestyle="--", alpha=0.5)
    axes[2].set_xlabel("VARI", color="white")
    axes[2].set_ylabel("Pixel count", color="white")
    axes[2].tick_params(colors="white")
    axes[2].set_title("VARI Distribution", color="white", fontsize=12, fontweight="bold")
    axes[2].legend(facecolor="#16213e", labelcolor="white")
    for spine in axes[2].spines.values():
        spine.set_edgecolor("#444")

    # Title
    fig.suptitle(
        f"{png_path.stem}   |   {health_label(mean_vari)}   |   VARI = {mean_vari:+.3f}   |   "
        f"Healthy: {healthy_pct:.0f}%  Stressed: {stressed_pct:.0f}%",
        color="white", fontsize=13, fontweight="bold", y=1.01
    )

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, f"{png_path.stem}_vari.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#1a1a2e")
    plt.close()
    print(f"  ✔ {png_path.name}  →  VARI {mean_vari:+.4f}  {health_label(mean_vari)}")

# ── Summary table ─────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print(f"{'Segment':<22} {'VARI Mean':>10} {'Std':>7} {'Healthy%':>10} {'Stressed%':>11} {'Health'}")
print("-" * 80)
for r in sorted(results, key=lambda x: x["mean_vari"], reverse=True):
    print(f"{r['name']:<22} {r['mean_vari']:>+10.4f} {r['std_vari']:>7.4f} "
          f"{r['healthy_pct']:>9.1f}% {r['stressed_pct']:>10.1f}%  {r['health']}")
print("=" * 80)
print(f"\n✔  Analysis saved to: {OUTPUT_DIR}")

# ── Summary comparison chart ───────────────────────────────────────────────────
if len(results) > 1:
    fig, ax = plt.subplots(figsize=(max(8, len(results) * 1.5), 5))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    names  = [r["name"].replace("crop_segment_", "Crop ") for r in results]
    values = [r["mean_vari"] for r in results]
    colors = ["#27ae60" if v > 0.05 else "#f39c12" if v > -0.05 else "#e74c3c" for v in values]

    bars = ax.bar(names, values, color=colors, edgecolor="#444", linewidth=0.8)
    ax.axhline(0, color="white", linewidth=1, linestyle="--", alpha=0.5)
    ax.set_ylabel("Mean VARI", color="white", fontsize=12)
    ax.set_title("VARI Crop Health Comparison", color="white", fontsize=14, fontweight="bold")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")

    # Value labels on bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.005,
                f"{val:+.3f}", ha="center", va="bottom", color="white", fontsize=9)

    legend_patches = [
        mpatches.Patch(color="#27ae60", label="Healthy (>0.05)"),
        mpatches.Patch(color="#f39c12", label="Moderate (-0.05–0.05)"),
        mpatches.Patch(color="#e74c3c", label="Stressed (<-0.05)"),
    ]
    ax.legend(handles=legend_patches, facecolor="#16213e", labelcolor="white")

    plt.tight_layout()
    comp_path = os.path.join(OUTPUT_DIR, "vari_comparison.png")
    plt.savefig(comp_path, dpi=150, bbox_inches="tight", facecolor="#1a1a2e")
    plt.close()
    print(f"✔  Comparison chart → {comp_path}")
