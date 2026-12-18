
from ultralytics import YOLO

# Load our trained model
model = YOLO(
    r"runs/detect/runs/detect/helmet_detection/weights/best.pt"
)

# Test on a new bike image
results = model.predict(
    source="test_bike.png",
    conf=0.25,
    save=True,
    show=False
)

print("Helmet detection completed!")
