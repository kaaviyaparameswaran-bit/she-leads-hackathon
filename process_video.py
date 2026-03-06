import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'
import sys
sys.path.append(r"d:\she leads hackathon\agoro_project")
import cv2
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm

from agoro_field_boundary_detector import FieldBoundaryDetector

def process_video(video_path, output_path):
    print(f"Loading model... (Using untrained COCO-pretrained backbone as no specific weights were found)")
    # Since we don't have a pretrained weight file for fields, we initialize a new instance.
    # It will use the COCO-pretrained ResNet50 backbone.
    model = FieldBoundaryDetector(model_path=Path("dummy.pth"), reset=True)
    # The default detector expects images of type np.ndarray (RGB) or Tensor.
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    polygons_mem = []
    print(f"Processing video: {width}x{height} @ {fps}fps, {total_frames} frames")

    for i in tqdm(range(total_frames)):
        ret, frame = cap.read()
        if not ret or i > 500:
            break
        
        # Only run prediction every 25 frames
        if i % 25 == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            try:
                polygons_mem = model.get_all_polygons(frame_rgb)
            except Exception:
                pass
        
        # Draw polygons
        for polygon in polygons_mem:
            if len(polygon) > 2:
                pts = np.array(polygon, np.int32)
                pts = pts.reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 0), thickness=2)

        out.write(frame)

    cap.release()
    out.release()
    print(f"Video saved to {output_path}")

if __name__ == "__main__":
    video_path = r"d:\she leads hackathon\WhatsApp Video 2026-03-05 at 11.10.09 PM.mp4"
    output_path = r"d:\she leads hackathon\processed_video.mp4"
    process_video(video_path, output_path)
