from pathlib import Path
import math

import cv2
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATASET_ROOT = ROOT / "helmet detection test dataset"
DATA_YAML = DATASET_ROOT / "data.yaml"
ROAD_MODEL = (
    ROOT / "runs" / "detect" / "runs" / "detect" / "helmet_detection" / "weights" / "best.pt"
)
RUNS_DIR = ROOT / "runs" / "detect"
RUN_NAME = "test_helmet_detection"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_IDS = {0, 1}


def validate_split(split: str) -> None:
    image_dir = DATASET_ROOT / split / "images"
    label_dir = DATASET_ROOT / split / "labels"
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(
            f"Create both directories before training: {image_dir} and {label_dir}"
        )

    images = sorted(
        path for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    labels = sorted(label_dir.glob("*.txt"))
    if not images:
        raise ValueError(f"No images found in {image_dir}")

    image_stems = {path.stem for path in images}
    label_stems = {path.stem for path in labels}
    missing_labels = image_stems - label_stems
    missing_images = label_stems - image_stems
    if missing_labels or missing_images:
        raise ValueError(
            f"{split} image/label mismatch. Images without labels: "
            f"{sorted(missing_labels)[:5]}; labels without images: "
            f"{sorted(missing_images)[:5]}"
        )

    class_counts = {0: 0, 1: 0}
    for label_path in labels:
        lines = label_path.read_text(encoding="utf-8").splitlines()
        for line_number, line in enumerate(lines, start=1):
            values = line.split()
            if len(values) != 5:
                raise ValueError(
                    f"{label_path}:{line_number} must contain "
                    "'class x_center y_center width height'."
                )
            try:
                class_value = float(values[0])
                coordinates = [float(value) for value in values[1:]]
            except ValueError as error:
                raise ValueError(
                    f"Non-numeric label at {label_path}:{line_number}"
                ) from error

            if not class_value.is_integer() or int(class_value) not in CLASS_IDS:
                raise ValueError(
                    f"Class ID must be 0 or 1 at {label_path}:{line_number}"
                )
            if not all(math.isfinite(value) for value in coordinates):
                raise ValueError(
                    f"Non-finite box coordinate at {label_path}:{line_number}"
                )

            x_center, y_center, width, height = coordinates
            if not (
                0 <= x_center <= 1
                and 0 <= y_center <= 1
                and 0 < width <= 1
                and 0 < height <= 1
                and x_center - width / 2 >= 0
                and x_center + width / 2 <= 1
                and y_center - height / 2 >= 0
                and y_center + height / 2 <= 1
            ):
                raise ValueError(
                    f"Box coordinates must fit within 0..1 at "
                    f"{label_path}:{line_number}"
                )

            class_counts[int(class_value)] += 1

    if not all(class_counts.values()):
        raise ValueError(
            f"Both classes must appear in {split}; found counts {class_counts}"
        )

    unreadable_images = [path for path in images if cv2.imread(str(path)) is None]
    if unreadable_images:
        raise ValueError(f"Unreadable image: {unreadable_images[0]}")

    print(f"{split}: {len(images)} images, class counts {class_counts}")


def main() -> None:
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Dataset configuration was not found: {DATA_YAML}")
    if not ROAD_MODEL.is_file():
        raise FileNotFoundError(
            f"Starting helmet model was not found: {ROAD_MODEL}"
        )

    for split in ("train", "val", "test"):
        validate_split(split)

    model = YOLO(str(ROAD_MODEL))
    model.train(
        data=str(DATA_YAML),
        epochs=30,
        imgsz=640,
        batch=4,
        device="cpu",
        workers=0,
        project=str(RUNS_DIR),
        name=RUN_NAME,
        exist_ok=True,
        patience=10,
        plots=True,
    )

    test_model_path = RUNS_DIR / RUN_NAME / "weights" / "best.pt"
    if not test_model_path.is_file():
        raise FileNotFoundError(
            f"Training completed without the expected checkpoint: {test_model_path}"
        )

    trained_model = YOLO(str(test_model_path))
    trained_model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=640,
        batch=4,
        device="cpu",
        workers=0,
        plots=True,
        project=str(RUNS_DIR),
        name="test_helmet_detection_eval",
        exist_ok=True,
    )
    print(f"TEST MODE model saved to: {test_model_path}")


if __name__ == "__main__":
    main()
