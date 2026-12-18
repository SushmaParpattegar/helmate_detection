import torch
import cv2
from ultralytics import YOLO

print("PyTorch:", torch.__version__)
print("OpenCV:", cv2.__version__)
print("CUDA Available:", torch.cuda.is_available())

print("All libraries imported successfully!")