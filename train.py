
from ultralytics import YOLO

# Load the pretrained YOLOv8 Nano model
model = YOLO("yolov8n.pt")

# Start training
results = model.train(
    data="helmet detection dataset/data.yaml",
    epochs=30,
    imgsz=640,
    batch=4,
    device="cpu",
    workers=0,
    project="runs/detect",
    name="helmet_detection",
    patience=10,
    plots=True
)

print("Training completed successfully!")
