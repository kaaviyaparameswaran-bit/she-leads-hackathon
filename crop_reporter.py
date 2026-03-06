"""
Comprehensive Crop Field Reporter
===================================
Combines RGB spectral indices with real-world API data:

  - VARI  : Vegetation / water health (RGB)
  - ExG   : Biomass / leaf density (RGB)
  - GRRI  : Soil brightness proxy (RGB)
  - SoilGrids REST API  : Soil pH, Nitrogen, Clay % (free, no API key)
  - Open-Meteo API      : Precipitation last 7 days, soil moisture (free, no API key)

Usage
-----
  # RGB indices only (no internet needed):
  python crop_reporter.py "Screenshot 2026-03-06 025920.png"

  # Full report with real soil + weather data (provide lat/lon of the field):
  python crop_reporter.py "Screenshot 2026-03-06 025920.png" --lat 20.5937 --lon 78.9629
"""
import matplotlib
matplotlib.use('Agg')

import sys
import os
import argparse
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from pathlib import Path
from datetime import datetime, timedelta

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False
    print("NOTE: 'requests' not installed — API calls will be skipped. Run: pip install requests")

# ── Argument Parsing ─────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Crop field health + soil + water reporter")
parser.add_argument("image", help="Path to the crop image (PNG/JPG)")
parser.add_argument("--lat", type=float, default=None, help="Latitude of the field centre")
parser.add_argument("--lon", type=float, default=None, help="Longitude of the field centre")
args = parser.parse_args()

IMAGE_PATH = args.image
LAT        = args.lat
LON        = args.lon

img_name    = Path(IMAGE_PATH).stem
output_path = str(Path(IMAGE_PATH).parent / f"{img_name}_full_report.png")

# ── Load image ───────────────────────────────────────────────────────────────
bgra = cv2.imread(IMAGE_PATH, cv2.IMREAD_UNCHANGED)
if bgra is None:
    print(f"ERROR: Cannot open {IMAGE_PATH}")
    sys.exit(1)

if bgra.ndim == 3 and bgra.shape[2] == 4:
    alpha = bgra[:, :, 3]
    bgr   = bgra[:, :, :3]
    mask  = alpha > 0
else:
    bgr  = bgra
    mask = np.ones(bgr.shape[:2], dtype=bool)

rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
r   = rgb[:, :, 0].astype(np.float32)
g   = rgb[:, :, 1].astype(np.float32)
b   = rgb[:, :, 2].astype(np.float32)

# ── RGB Spectral Indices ─────────────────────────────────────────────────────
# VARI – Vegetation / water health
denom_vari  = g + r - b
denom_vari[denom_vari == 0] = 1e-6
vari = np.clip((g - r) / denom_vari, -1.0, 1.0)

# ExG – Excess Green (biomass / leaf density)
total_rgb   = r + g + b
total_rgb[total_rgb == 0] = 1e-6
r_n = r / total_rgb;  g_n = g / total_rgb;  b_n = b / total_rgb
exg = np.clip(2 * g_n - r_n - b_n, -1.0, 1.0)

# GRRI – Green-Red Ratio Index (nitrogen / chlorophyll proxy from RGB)
denom_grri  = r.copy()
denom_grri[denom_grri == 0] = 1e-6
grri = np.clip(g / denom_grri, 0.0, 3.0)

# Extract only valid (crop) pixels
vari_vals  = vari[mask]
exg_vals   = exg[mask]
grri_vals  = grri[mask]

mean_vari  = float(vari_vals.mean())
mean_exg   = float(exg_vals.mean())
mean_grri  = float(grri_vals.mean())

# Derived interpretations
healthy_pct  = float((vari_vals > 0.05).sum() / len(vari_vals) * 100)
stressed_pct = float((vari_vals < -0.05).sum() / len(vari_vals) * 100)
biomass_pct  = float((exg_vals > 0.1).sum() / len(exg_vals) * 100)

def vari_level(v):
    if v > 0.15:  return "Very Healthy"
    if v > 0.05:  return "Healthy"
    if v > -0.05: return "Moderate"
    if v > -0.15: return "Stressed"
    return               "Very Stressed"

def water_status(v):
    """VARI correlates with leaf water content."""
    if v > 0.15: return "Well Irrigated"
    if v > 0.0:  return "Adequate"
    if v > -0.1: return "Mild Deficit"
    return              "Drought Stress"

def nitrogen_proxy(grri):
    """GRRI > 1 means more green than red → higher chlorophyll/N."""
    if grri > 1.3: return "High (N-rich)"
    if grri > 1.0: return "Adequate"
    if grri > 0.8: return "Low"
    return               "Deficient"

print(f"\n  Image       : {img_name}")
print(f"  VARI        : {mean_vari:+.4f}  ({vari_level(mean_vari)})")
print(f"  ExG         : {mean_exg:+.4f}  (biomass density)")
print(f"  GRRI        : {mean_grri:.4f}  ({nitrogen_proxy(mean_grri)})")
print(f"  Water       : {water_status(mean_vari)}")
print(f"  Healthy px  : {healthy_pct:.1f}%")
print(f"  Stressed px : {stressed_pct:.1f}%")

# ── API: SoilGrids ────────────────────────────────────────────────────────────
soil_data = {}
if LAT is not None and LON is not None and HAS_REQUESTS:
    print(f"\n  Fetching SoilGrids data for ({LAT}, {LON})...")
    try:
        props   = "phh2o,nitrogen,clay"
        depths  = "0-5cm,5-15cm"
        url     = (f"https://rest.isric.org/soilgrids/v2.0/properties/query"
                   f"?lon={LON}&lat={LAT}"
                   f"&property={props.replace(',','&property=')}"
                   f"&depth={depths.replace(',','&depth=')}"
                   f"&value=mean")
        resp = requests.get(url, timeout=15)
        if resp.status_code == 200:
            js = resp.json()
            for layer in js.get("properties", {}).get("layers", []):
                name = layer["name"]
                for d in layer.get("depths", []):
                    key = f"{name}_{d['label']}"
                    val = d["values"].get("mean")
                    if val is not None:
                        # SoilGrids returns: pH×10, N in cg/kg, clay in g/kg
                        if name == "phh2o":
                            soil_data[key] = round(val / 10, 2)
                        elif name == "nitrogen":
                            soil_data[key] = round(val / 10, 2)   # cg/kg → g/kg
                        else:
                            soil_data[key] = round(val / 10, 2)   # g/kg → %
            print(f"  SoilGrids   : {json.dumps(soil_data, indent=4)}")
        else:
            print(f"  SoilGrids   : HTTP {resp.status_code}")
    except Exception as e:
        print(f"  SoilGrids   : Error — {e}")

# ── API: Open-Meteo (weather + soil moisture) ─────────────────────────────────
weather_data = {}
if LAT is not None and LON is not None and HAS_REQUESTS:
    print(f"  Fetching Open-Meteo weather data...")
    try:
        end   = datetime.utcnow().date()
        start = end - timedelta(days=7)
        url   = (f"https://api.open-meteo.com/v1/forecast"
                 f"?latitude={LAT}&longitude={LON}"
                 f"&daily=precipitation_sum"
                 f"&hourly=soil_moisture_0_to_1cm"
                 f"&past_days=7&forecast_days=0"
                 f"&timezone=auto")
        resp = requests.get(url, timeout=15)
        if resp.status_code == 200:
            js    = resp.json()
            daily = js.get("daily", {})
            hrly  = js.get("hourly", {})
            precip = daily.get("precipitation_sum", [])
            sm     = hrly.get("soil_moisture_0_to_1cm", [])
            weather_data["precip_7d_mm"]     = round(sum(p for p in precip if p is not None), 2)
            valid_sm = [s for s in sm if s is not None]
            weather_data["soil_moisture_avg"] = round(sum(valid_sm) / len(valid_sm), 4) if valid_sm else None
            print(f"  Open-Meteo  : {json.dumps(weather_data)}")
        else:
            print(f"  Open-Meteo  : HTTP {resp.status_code}")
    except Exception as e:
        print(f"  Open-Meteo  : Error — {e}")

# ── Build Report Figure ───────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 10))
fig.patch.set_facecolor("#0d1117")
gs  = gridspec.GridSpec(2, 4, figure=fig, hspace=0.4, wspace=0.35)

DARK   = "#0d1117"
PANEL  = "#161b22"
GREEN  = "#2ea043"
YELLOW = "#d29922"
RED    = "#da3633"
TEAL   = "#00d4aa"
WHITE  = "#f0f6fc"
GREY   = "#8b949e"

def panel_bg(ax):
    ax.set_facecolor(PANEL)
    for sp in ax.spines.values(): sp.set_edgecolor("#30363d")

# Panel 0 – Original crop
ax0 = fig.add_subplot(gs[0, 0])
ax0.imshow(rgb)
ax0.set_title("Original Crop", color=WHITE, fontsize=11, fontweight="bold", pad=6)
ax0.axis("off")

# Panel 1 – VARI heatmap
ax1 = fig.add_subplot(gs[0, 1])
vari_show = np.where(mask, vari, np.nan)
im1 = ax1.imshow(vari_show, cmap="RdYlGn", vmin=-0.4, vmax=0.4)
cb1 = plt.colorbar(im1, ax=ax1, fraction=0.04, pad=0.02)
cb1.ax.tick_params(colors=GREY, labelsize=7)
ax1.set_title("VARI  (Health/Water)", color=WHITE, fontsize=11, fontweight="bold", pad=6)
ax1.axis("off")

# Panel 2 – ExG heatmap
ax2 = fig.add_subplot(gs[0, 2])
exg_show = np.where(mask, exg, np.nan)
im2 = ax2.imshow(exg_show, cmap="Greens", vmin=-0.1, vmax=0.4)
cb2 = plt.colorbar(im2, ax=ax2, fraction=0.04, pad=0.02)
cb2.ax.tick_params(colors=GREY, labelsize=7)
ax2.set_title("ExG  (Biomass Density)", color=WHITE, fontsize=11, fontweight="bold", pad=6)
ax2.axis("off")

# Panel 3 – GRRI (nitrogen proxy) heatmap
ax3 = fig.add_subplot(gs[0, 3])
grri_show = np.where(mask, grri, np.nan)
im3 = ax3.imshow(grri_show, cmap="YlGn", vmin=0.8, vmax=1.6)
cb3 = plt.colorbar(im3, ax=ax3, fraction=0.04, pad=0.02)
cb3.ax.tick_params(colors=GREY, labelsize=7)
ax3.set_title("GRRI  (Chlorophyll/N proxy)", color=WHITE, fontsize=11, fontweight="bold", pad=6)
ax3.axis("off")

# Panel 4 – VARI histogram
ax4 = fig.add_subplot(gs[1, 0])
panel_bg(ax4)
ax4.hist(vari_vals, bins=50, color=TEAL, alpha=0.85, edgecolor="none")
ax4.axvline(mean_vari, color="#ff6b6b", lw=2, label=f"Mean: {mean_vari:+.3f}")
ax4.axvline(0, color=WHITE, lw=1, ls="--", alpha=0.4)
ax4.set_xlabel("VARI", color=GREY, fontsize=9)
ax4.set_ylabel("Pixel count", color=GREY, fontsize=9)
ax4.tick_params(colors=GREY, labelsize=8)
ax4.legend(facecolor=PANEL, labelcolor=WHITE, fontsize=8)
ax4.set_title("VARI Distribution", color=WHITE, fontsize=11, fontweight="bold")

# Panel 5 – Metrics summary card
ax5 = fig.add_subplot(gs[1, 1])
ax5.set_facecolor(PANEL)
ax5.axis("off")
for sp in ax5.spines.values(): sp.set_edgecolor("#30363d")

def status_color(label):
    if "Healthy" in label or "High" in label or "Rich" in label or "Irrigat" in label or "dequ" in label: return GREEN
    if "Moderate" in label or "Low" in label or "Adequate" in label or "Mild" in label: return YELLOW
    return RED

lines = [
    ("VEGETATION HEALTH", ""),
    (f"  VARI Mean",       f"{mean_vari:+.4f}  {vari_level(mean_vari)}"),
    (f"  Healthy Pixels",  f"{healthy_pct:.1f}%"),
    (f"  Stressed Pixels", f"{stressed_pct:.1f}%"),
    ("", ""),
    ("WATER STATUS", ""),
    (f"  Leaf Water",      water_status(mean_vari)),
    ("", ""),
    ("NUTRIENTS (RGB proxy)", ""),
    (f"  ExG (Biomass)",   f"{mean_exg:+.4f}   {biomass_pct:.0f}% dense"),
    (f"  GRRI (N proxy)",  f"{mean_grri:.4f}   {nitrogen_proxy(mean_grri)}"),
]
y = 0.97
for label, val in lines:
    if not label and not val:
        y -= 0.04
        continue
    if not val:
        ax5.text(0.04, y, label, color=TEAL, fontsize=9, fontweight="bold",
                 transform=ax5.transAxes, va="top")
    else:
        ax5.text(0.04, y, label, color=GREY, fontsize=8, transform=ax5.transAxes, va="top")
        c = status_color(val)
        ax5.text(0.55, y, val, color=c, fontsize=8, fontweight="bold",
                 transform=ax5.transAxes, va="top")
    y -= 0.09

ax5.set_title("RGB Index Summary", color=WHITE, fontsize=11, fontweight="bold")

# Panel 6 – SoilGrids data card
ax6 = fig.add_subplot(gs[1, 2])
ax6.set_facecolor(PANEL)
ax6.axis("off")
for sp in ax6.spines.values(): sp.set_edgecolor("#30363d")
ax6.set_title("Soil Data (SoilGrids)", color=WHITE, fontsize=11, fontweight="bold")

if soil_data:
    y = 0.92
    for k, v in soil_data.items():
        unit = "pH" if "phh" in k else "g/kg" if "nitrogen" in k else "%"
        label = k.replace("phh2o", "pH").replace("nitrogen", "Nitrogen").replace("clay", "Clay")
        ax6.text(0.04, y, label, color=GREY, fontsize=8, transform=ax6.transAxes, va="top")
        ax6.text(0.72, y, f"{v} {unit}", color=WHITE, fontsize=8, fontweight="bold",
                 transform=ax6.transAxes, va="top")
        y -= 0.10
elif LAT is not None:
    ax6.text(0.1, 0.5, "API call failed\n(check internet)", color=RED, fontsize=10,
             transform=ax6.transAxes, va="center", ha="left")
else:
    ax6.text(0.05, 0.55, "Provide --lat and --lon\nto fetch real soil data\nfrom SoilGrids API",
             color=GREY, fontsize=9, transform=ax6.transAxes, va="center")
    ax6.text(0.05, 0.25, "Example:\npython crop_reporter.py img.png\n--lat 20.59 --lon 78.96",
             color="#444d56", fontsize=8, fontfamily="monospace", transform=ax6.transAxes, va="center")

# Panel 7 – Weather/moisture card
ax7 = fig.add_subplot(gs[1, 3])
ax7.set_facecolor(PANEL)
ax7.axis("off")
for sp in ax7.spines.values(): sp.set_edgecolor("#30363d")
ax7.set_title("Weather Data (Open-Meteo)", color=WHITE, fontsize=11, fontweight="bold")

if weather_data:
    y = 0.85
    wlines = [
        ("Precipitation (7d)", f"{weather_data.get('precip_7d_mm','N/A')} mm"),
        ("Soil Moisture",      f"{weather_data.get('soil_moisture_avg','N/A')} m³/m³"),
        ("Irrigation Need",    "Low" if (weather_data.get('precip_7d_mm') or 0) > 20 else "High"),
    ]
    for label, val in wlines:
        ax7.text(0.04, y, label, color=GREY, fontsize=9, transform=ax7.transAxes, va="top")
        c = GREEN if "Low" in val else (RED if "High" in val else WHITE)
        ax7.text(0.60, y, val, color=c, fontsize=9, fontweight="bold",
                 transform=ax7.transAxes, va="top")
        y -= 0.16
elif LAT is not None:
    ax7.text(0.1, 0.5, "API call failed\n(check internet)", color=RED, fontsize=10,
             transform=ax7.transAxes, va="center", ha="left")
else:
    ax7.text(0.05, 0.55, "Provide --lat and --lon\nto fetch real weather data\nfrom Open-Meteo API",
             color=GREY, fontsize=9, transform=ax7.transAxes, va="center")

# Main title
fig.suptitle(
    f"Crop Field Analysis Report  |  {img_name}  |  {datetime.now().strftime('%Y-%m-%d %H:%M')}",
    color=WHITE, fontsize=14, fontweight="bold", y=1.01
)

plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close()
print(f"\nReport saved -> {output_path}")
