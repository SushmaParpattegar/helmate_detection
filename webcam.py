from pathlib import Path
import time

import cv2
import numpy as np
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
ROAD_HELMET_MODEL_PATH = (
    ROOT / "runs" / "detect" / "runs" / "detect" / "helmet_detection" / "weights" / "best.pt"
)
TEST_HELMET_MODEL_PATH = (
    ROOT / "runs" / "detect" / "test_helmet_detection" / "weights" / "best.pt"
)
SCENE_MODEL_PATH = ROOT / "yolov8n.pt"
WINDOW_NAME = "YOLOv8 Helmet Detection"
HELMET_CONFIDENCE = 0.25
SCENE_CONFIDENCE = 0.25
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
INFERENCE_SIZE = 416


def class_id_for_name(model: YOLO, expected_name: str) -> int:
    for class_id, class_name in model.names.items():
        if class_name == expected_name:
            return int(class_id)
    raise ValueError(f"Model {model} does not contain class '{expected_name}'.")


def choose_mode() -> str | None:
    menu_name = "Helmet Detection - Choose Mode"
    choice = {"mode": None}

    def handle_click(event: int, x: int, y: int, *_args: object) -> None:
        del _args
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if 200 <= y <= 370:
            if 50 <= x <= 430:
                choice["mode"] = "test"
            elif 470 <= x <= 850:
                choice["mode"] = "road"

    cv2.namedWindow(menu_name)
    cv2.setMouseCallback(menu_name, handle_click)

    while choice["mode"] is None:
        screen = np.zeros((520, 900, 3), dtype=np.uint8)
        cv2.putText(
            screen, "YOLOv8 Helmet Detection", (205, 100),
            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2
        )
        cv2.rectangle(screen, (50, 200), (430, 370), (70, 70, 70), -1)
        cv2.rectangle(screen, (470, 200), (850, 370), (70, 70, 70), -1)
        cv2.putText(
            screen, "TEST MODE", (145, 275),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 220, 255), 2
        )
        cv2.putText(
            screen, "All people", (155, 320),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
        )
        cv2.putText(
            screen, "REAL-WORLD MODE", (505, 275),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2
        )
        cv2.putText(
            screen, "Bicycle/motorcycle riders", (505, 320),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
        )
        cv2.putText(
            screen, "Press 1 or 2 to select, Q to quit", (260, 440),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2
        )
        cv2.putText(
            screen, "TEST MODE requires its own labeled dataset and trained model",
            (165, 485), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1
        )
        cv2.imshow(menu_name, screen)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("1"):
            choice["mode"] = "test"
        elif key == ord("2"):
            choice["mode"] = "road"
        elif key in (ord("q"), 27):
            cv2.destroyWindow(menu_name)
            return None

    cv2.destroyWindow(menu_name)
    return choice["mode"]


def box_intersection_over_person(person_box: tuple[float, ...], vehicle_box: tuple[float, ...]) -> float:
    px1, py1, px2, py2 = person_box
    vx1, vy1, vx2, vy2 = vehicle_box
    intersection_width = max(0.0, min(px2, vx2) - max(px1, vx1))
    intersection_height = max(0.0, min(py2, vy2) - max(py1, vy1))
    intersection_area = intersection_width * intersection_height
    person_area = max(0.0, px2 - px1) * max(0.0, py2 - py1)
    return intersection_area / person_area if person_area else 0.0


def is_rider(person_box: tuple[float, ...], vehicle_boxes: list[tuple[float, ...]]) -> bool:
    px1, py1, px2, py2 = person_box
    person_height = py2 - py1
    person_center_x = (px1 + px2) / 2

    for vehicle_box in vehicle_boxes:
        vx1, vy1, vx2, vy2 = vehicle_box
        vehicle_width = vx2 - vx1
        expanded_left = vx1 - vehicle_width * 0.2
        expanded_right = vx2 + vehicle_width * 0.2
        vertically_overlaps = py2 >= vy1 and py1 <= vy2 + person_height * 0.35
        overlaps_vehicle = box_intersection_over_person(person_box, vehicle_box) >= 0.05
        center_over_vehicle = expanded_left <= person_center_x <= expanded_right

        if vertically_overlaps and (overlaps_vehicle or center_over_vehicle):
            return True

    return False


def head_crop(frame: np.ndarray, person_box: tuple[float, ...]) -> np.ndarray | None:
    frame_height, frame_width = frame.shape[:2]
    x1, y1, x2, y2 = person_box
    x1 = max(0, min(frame_width, int(x1)))
    x2 = max(0, min(frame_width, int(x2)))
    y1 = max(0, min(frame_height, int(y1)))
    y2 = max(0, min(frame_height, int(y1 + (y2 - y1) * 0.4)))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def classify_people(
    frame: np.ndarray,
    people: list[tuple[tuple[float, ...], float]],
    helmet_model: YOLO,
    without_helmet_id: int,
    with_helmet_id: int,
) -> list[tuple[tuple[float, ...], float, str, float | None]]:
    crops: list[np.ndarray] = []
    selected_people: list[tuple[tuple[float, ...], float]] = []

    for person_box, person_confidence in people:
        crop = head_crop(frame, person_box)
        if crop is not None:
            crops.append(crop)
            selected_people.append((person_box, person_confidence))

    if not crops:
        return []

    predictions = helmet_model.predict(
        source=crops,
        conf=HELMET_CONFIDENCE,
        imgsz=INFERENCE_SIZE,
        verbose=False,
    )
    classified = []

    for (person_box, person_confidence), prediction in zip(selected_people, predictions):
        if len(prediction.boxes):
            best_index = int(prediction.boxes.conf.argmax().item())
            class_id = int(prediction.boxes.cls[best_index].item())
            confidence = float(prediction.boxes.conf[best_index].item())
            if class_id == with_helmet_id:
                status = "with_helmet"
            elif class_id == without_helmet_id:
                status = "without_helmet"
            else:
                raise ValueError(f"Unexpected helmet class ID: {class_id}")
        else:
            status = "without_helmet"
            confidence = None

        classified.append((person_box, person_confidence, status, confidence))

    return classified


def draw_detections(
    frame: np.ndarray,
    classified_people: list[tuple[tuple[float, ...], float, str, float | None]],
    mode: str,
) -> np.ndarray:
    counts = {"with_helmet": 0, "without_helmet": 0}
    for person_box, person_confidence, status, helmet_confidence in classified_people:
        counts[status] += 1
        x1, y1, x2, y2 = (int(value) for value in person_box)
        color = (0, 200, 0) if status == "with_helmet" else (0, 0, 255)
        if helmet_confidence is None:
            score_label = f"person {person_confidence:.2f}"
        else:
            score_label = f"{helmet_confidence:.2f}"
        label = f"{status.replace('_', ' ').title()} {score_label}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame, label, (x1, max(25, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
        )

    mode_label = "TEST MODE - ALL PEOPLE" if mode == "test" else "REAL-WORLD MODE - RIDERS"
    cv2.putText(
        frame, mode_label, (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2
    )
    cv2.putText(
        frame, f"With Helmet: {counts['with_helmet']}", (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2
    )
    cv2.putText(
        frame, f"Without Helmet: {counts['without_helmet']}", (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
    )

    if mode == "road" and counts["without_helmet"] > 0:
        cv2.putText(
            frame, "WARNING: RIDER WITHOUT HELMET", (20, 150),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2
        )

    cv2.putText(
        frame, "M: mode menu  Q: quit", (20, frame.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2
    )
    return frame


def run_webcam(
    mode: str,
    helmet_model: YOLO,
    scene_model: YOLO,
    person_id: int,
    bicycle_id: int,
    motorcycle_id: int,
    without_helmet_id: int,
    with_helmet_id: int,
) -> bool:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            "Cannot open webcam 0. Check that it is connected and not being used "
            "by another application."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    scene_class_ids = [person_id, bicycle_id, motorcycle_id]
    fps = 0.0
    try:
        while True:
            frame_start = time.perf_counter()
            success, frame = cap.read()
            if not success:
                raise RuntimeError("Webcam stopped returning frames.")

            if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
                frame = cv2.resize(
                    frame,
                    (FRAME_WIDTH, FRAME_HEIGHT),
                    interpolation=cv2.INTER_AREA,
                )

            scene_result = scene_model.predict(
                source=frame,
                conf=SCENE_CONFIDENCE,
                classes=scene_class_ids,
                imgsz=INFERENCE_SIZE,
                verbose=False,
            )[0]
            people = []
            vehicle_boxes = []

            for detection in scene_result.boxes:
                class_id = int(detection.cls[0].item())
                box = tuple(float(value) for value in detection.xyxy[0].tolist())
                confidence = float(detection.conf[0].item())
                if class_id == person_id:
                    people.append((box, confidence))
                elif class_id in (bicycle_id, motorcycle_id):
                    vehicle_boxes.append(box)

            if mode == "road":
                people = [
                    person for person in people
                    if is_rider(person[0], vehicle_boxes)
                ]

            classified_people = classify_people(
                frame,
                people,
                helmet_model,
                without_helmet_id,
                with_helmet_id,
            )
            annotated = draw_detections(frame, classified_people, mode)
            elapsed = time.perf_counter() - frame_start
            current_fps = 1.0 / max(elapsed, 1e-6)
            fps = current_fps if fps == 0.0 else 0.9 * fps + 0.1 * current_fps
            cv2.putText(
                annotated,
                f"FPS: {fps:.1f}",
                (20, 185),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2,
            )
            cv2.imshow(WINDOW_NAME, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                return False
            if key == ord("m"):
                return True
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    if not SCENE_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Required model file was not found: {SCENE_MODEL_PATH}")
    scene_model = YOLO(str(SCENE_MODEL_PATH))
    person_id = class_id_for_name(scene_model, "person")
    bicycle_id = class_id_for_name(scene_model, "bicycle")
    motorcycle_id = class_id_for_name(scene_model, "motorcycle")
    helmet_models: dict[str, tuple[YOLO, int, int]] = {}

    while True:
        mode = choose_mode()
        if mode is None:
            break
        if mode == "test":
            model_path = TEST_HELMET_MODEL_PATH
        else:
            model_path = ROAD_HELMET_MODEL_PATH

        if not model_path.is_file():
            if mode == "test":
                print(
                    "TEST MODE is not trained yet. Add and validate its labeled dataset, "
                    "then run train_test_model.py."
                )
            else:
                print(f"Road helmet model was not found: {model_path}")
            continue

        if mode not in helmet_models:
            helmet_model = YOLO(str(model_path))
            helmet_models[mode] = (
                helmet_model,
                class_id_for_name(helmet_model, "without_helmet"),
                class_id_for_name(helmet_model, "with_helmet"),
            )
        helmet_model, without_helmet_id, with_helmet_id = helmet_models[mode]

        if not run_webcam(
            mode,
            helmet_model,
            scene_model,
            person_id,
            bicycle_id,
            motorcycle_id,
            without_helmet_id,
            with_helmet_id,
        ):
            break


if __name__ == "__main__":
    main()
