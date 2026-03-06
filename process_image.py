import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'
import sys
sys.path.append(r"d:\she leads hackathon\agoro_project")
import cv2
import torch
import numpy as np
from pathlib import Path

from agoro_field_boundary_detector import FieldBoundaryDetector

def process_image(image_path, output_path):
    print(f"Loading model... (Using untrained COCO-pretrained backbone as no specific weights were found)")
    # Since we don't have a pretrained weight file for fields, we initialize a new instance.
    # It will use the COCO-pretrained ResNet50 backbone.
    model = FieldBoundaryDetector(model_path=Path("dummy.pth"), reset=True)
    
    # Read the image
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Error: Could not open image {image_path}")
        return

    print(f"Processing image: {frame.shape[1]}x{frame.shape[0]}")

    # Open CV reads in BGR, we need RGB for the model if it's based on standard torchvision
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Predict polygons
    polygons_mem = []
    try:
        polygons_mem = model.get_all_polygons(frame_rgb)
    except Exception as e:
        print(f"Prediction failed: {e}")
        pass
    
    # Draw polygons
    for polygon in polygons_mem:
        if len(polygon) > 2:
            pts = np.array(polygon, np.int32)
            pts = pts.reshape((-1, 1, 2))
            cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 0), thickness=2)

    # Save the processed image
    cv2.imwrite(output_path, frame)
    print(f"Image saved to {output_path}")

if __name__ == "__main__":
    image_path = r"d:\she leads hackathon\crop.png"
    output_path = r"d:\she leads hackathon\processed_crop.png"
    process_image(image_path, output_path)
