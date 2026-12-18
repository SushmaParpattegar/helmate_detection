from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
MODEL_PATH = (
    ROOT / "runs" / "detect" / "runs" / "detect" / "helmet_detection" / "weights" / "best.pt"
)


def report_check(name: str, passed: bool, details: str) -> bool:
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}: {details}")
    return passed


def main() -> None:
    results = []

    python_version = sys.version.split()[0]
    python_supported = sys.version_info >= (3, 8)
    results.append(
        report_check(
            "Python version",
            python_supported,
            f"{python_version} (requires Python 3.8 or newer)",
        )
    )

    torch = None
    try:
        import torch as torch_module
    except (ImportError, OSError) as error:
        results.append(report_check("PyTorch version", False, str(error)))
        results.append(
            report_check("CUDA/GPU available", False, "cannot check because PyTorch is unavailable")
        )
    else:
        torch = torch_module
        results.append(report_check("PyTorch version", True, torch.__version__))
        try:
            cuda_available = torch.cuda.is_available()
        except RuntimeError as error:
            results.append(report_check("CUDA/GPU available", False, str(error)))
        else:
            cuda_details = (
                "CUDA is available"
                if cuda_available
                else "CUDA is unavailable; CPU inference can still be used"
            )
            results.append(
                report_check("CUDA/GPU available", cuda_available, cuda_details)
            )

    yolo_class = None
    try:
        import ultralytics
        from ultralytics import YOLO
    except (ImportError, OSError) as error:
        results.append(report_check("Ultralytics version", False, str(error)))
    else:
        yolo_class = YOLO
        results.append(
            report_check("Ultralytics version", True, ultralytics.__version__)
        )

    try:
        import cv2
    except (ImportError, OSError) as error:
        results.append(report_check("OpenCV installed", False, str(error)))
    else:
        results.append(report_check("OpenCV installed", True, cv2.__version__))

    model_exists = MODEL_PATH.is_file()
    results.append(
        report_check(
            "Trained model file exists",
            model_exists,
            str(MODEL_PATH),
        )
    )

    if not model_exists:
        results.append(
            report_check("Trained model loads", False, "model file is missing")
        )
    elif yolo_class is None:
        results.append(
            report_check("Trained model loads", False, "Ultralytics is unavailable")
        )
    else:
        try:
            model = yolo_class(str(MODEL_PATH))
        except Exception as error:
            results.append(
                report_check(
                    "Trained model loads",
                    False,
                    f"{type(error).__name__}: {error}",
                )
            )
        else:
            results.append(
                report_check(
                    "Trained model loads",
                    True,
                    f"loaded successfully; classes: {model.names}",
                )
            )

    passed = sum(results)
    print(f"\nSystem check: {passed}/{len(results)} checks passed.")
    if passed != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
