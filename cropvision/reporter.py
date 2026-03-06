"""
Reporter – saves per-segment PNG analysis cards + comparison chart
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import cv2
from pathlib import Path
from typing import List

from .analyser import Analyser

DARK  = "#0d1117"
PANEL = "#161b22"
WHITE = "#f0f6fc"
GREY  = "#8b949e"
TEAL  = "#00d4aa"
GREEN = "#2ea043"
YELLOW = "#d29922"
RED   = "#da3633"


class Reporter:
    """Generate visual reports for crop segments."""

    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_segment_report(
        self,
        image_rgb: np.ndarray,
        mask: np.ndarray,
        metrics: dict,
        segment_id: int,
        extra_data: dict = None,   # soil + weather from APIs
    ) -> Path:
        """
        Save a 3-panel analysis card (original | VARI heatmap | histogram)
        for a single crop segment.
        """
        analyser = Analyser()
        vari_map = analyser.compute_vari(image_rgb)
        exg_map  = analyser.compute_exg(image_rgb)

        # Crop to bounding box
        bb   = metrics["bbox"]
        crop_rgb  = image_rgb[bb["y0"]:bb["y1"]+1, bb["x0"]:bb["x1"]+1]
        crop_mask = mask[bb["y0"]:bb["y1"]+1, bb["x0"]:bb["x1"]+1]
        crop_vari = vari_map[bb["y0"]:bb["y1"]+1, bb["x0"]:bb["x1"]+1]
        vari_show = np.where(crop_mask, crop_vari, np.nan)
        vari_vals = vari_map[mask]

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.patch.set_facecolor(DARK)

        # Panel 1 – Original
        axes[0].imshow(crop_rgb)
        axes[0].set_title("Original Crop", color=WHITE, fontsize=12, fontweight="bold")
        axes[0].axis("off")

        # Panel 2 – VARI heatmap
        im = axes[1].imshow(vari_show, cmap="RdYlGn", vmin=-0.4, vmax=0.4)
        cb = plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
        cb.ax.tick_params(colors=GREY, labelsize=7)
        axes[1].set_title("VARI Health Map", color=WHITE, fontsize=12, fontweight="bold")
        axes[1].axis("off")

        # Panel 3 – Histogram
        axes[2].set_facecolor(PANEL)
        axes[2].hist(vari_vals, bins=50, color=TEAL, alpha=0.85, edgecolor="none")
        mean_v = metrics["vari"]["mean"]
        axes[2].axvline(mean_v, color="#ff6b6b", lw=2, label=f"Mean: {mean_v:+.3f}")
        axes[2].axvline(0, color=WHITE, lw=1, ls="--", alpha=0.4)
        axes[2].set_xlabel("VARI", color=GREY)
        axes[2].set_ylabel("Pixel count", color=GREY)
        axes[2].tick_params(colors=GREY, labelsize=8)
        axes[2].legend(facecolor=PANEL, labelcolor=WHITE, fontsize=8)
        for sp in axes[2].spines.values(): sp.set_edgecolor("#444")
        axes[2].set_title("VARI Distribution", color=WHITE, fontsize=12, fontweight="bold")

        title = (
            f"Segment {segment_id:02d}  |  {metrics['vari']['label']}  |  "
            f"VARI={mean_v:+.3f}  |  "
            f"Healthy: {metrics['vari']['healthy_pct']}%  "
            f"Stressed: {metrics['vari']['stressed_pct']}%"
        )
        fig.suptitle(title, color=WHITE, fontsize=12, fontweight="bold")

        out = self.output_dir / f"segment_{segment_id:02d}.png"
        plt.tight_layout()
        plt.savefig(out, dpi=130, bbox_inches="tight", facecolor=DARK)
        plt.close()
        return out

    def save_overview(self, image_rgb: np.ndarray, segments: list) -> Path:
        """
        Save an annotated overview image: all segment borders coloured
        by VARI health.
        """
        overlay = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        for seg in segments:
            mask   = seg["mask"]
            mean_v = seg["metrics"]["vari"]["mean"]
            # colour by health: green→yellow→red
            t = (np.clip(mean_v, -0.4, 0.4) + 0.4) / 0.8
            colour = (int(255*(1-t)), int(255*t), 0)
            # fill
            layer = np.zeros_like(overlay)
            layer[mask] = colour
            cv2.addWeighted(layer, 0.35, overlay, 1.0, 0, overlay)
            # border + label
            contours, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(overlay, contours, -1, colour, 2)
            cx = seg["metrics"]["centroid"]["x"]
            cy = seg["metrics"]["centroid"]["y"]
            label = f"{seg['id']:02d}: {mean_v:+.2f}"
            cv2.putText(overlay, label, (cx-20, cy+4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1, cv2.LINE_AA)

        out = self.output_dir / "overview.png"
        cv2.imwrite(str(out), overlay)
        return out

    def save_comparison_chart(self, segments: list) -> Path:
        """Bar chart comparing VARI mean across all segments."""
        ids    = [f"S{s['id']:02d}" for s in segments]
        values = [s["metrics"]["vari"]["mean"] for s in segments]
        colors = [GREEN if v > 0.05 else YELLOW if v > -0.05 else RED for v in values]

        fig, ax = plt.subplots(figsize=(max(8, len(segments)*0.9), 5))
        fig.patch.set_facecolor(DARK)
        ax.set_facecolor(PANEL)
        bars = ax.bar(ids, values, color=colors, edgecolor="#30363d", linewidth=0.8)
        ax.axhline(0, color=WHITE, lw=1, ls="--", alpha=0.4)
        ax.set_ylabel("Mean VARI", color=GREY)
        ax.set_title("Crop Health Comparison (VARI)", color=WHITE, fontsize=13, fontweight="bold")
        ax.tick_params(colors=GREY, labelsize=8)
        for sp in ax.spines.values(): sp.set_edgecolor("#30363d")
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, val + 0.005,
                    f"{val:+.3f}", ha="center", va="bottom", color=WHITE, fontsize=8)

        plt.tight_layout()
        out = self.output_dir / "comparison.png"
        plt.savefig(out, dpi=130, bbox_inches="tight", facecolor=DARK)
        plt.close()
        return out
