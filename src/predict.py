"""
Car Detection - Inference Script
Run predictions on single or multiple test images with visualization
"""

import os
import argparse
import subprocess
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from pathlib import Path

IMAGE_SIZE = 224
IMAGE_WIDTH = 676
IMAGE_HEIGHT = 380
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def resolve_output_path(output_arg):
    """Resolve output paths relative to project root instead of current shell folder."""
    if not output_arg:
        return None

    out_path = Path(output_arg)
    if out_path.is_absolute():
        return str(out_path)
    return str((PROJECT_ROOT / out_path).resolve())


def maybe_forward_with_compatible_python(exc):
    """Retry execution with a compatible interpreter on known Keras load mismatches."""
    if os.environ.get("CAR_PREDICT_NO_FORWARD") == "1":
        return False

    err_text = str(exc)
    compatibility_markers = [
        "could not be deserialized",
        "Unrecognized keyword arguments passed to BatchNormalization",
        "renorm_momentum",
    ]
    if not any(marker in err_text for marker in compatibility_markers):
        return False

    candidates = [
        Path.home() / "AppData" / "Local" / "Programs" / "Python" / "Python311" / "python.exe",
    ]

    current_exe = Path(sys.executable).resolve()
    script_path = Path(__file__).resolve()

    for exe in candidates:
        if exe.exists() and exe.resolve() != current_exe:
            print("Detected model compatibility issue in current Python environment.")
            print(f"Retrying with: {exe}")
            env = os.environ.copy()
            env["CAR_PREDICT_NO_FORWARD"] = "1"
            cmd = [str(exe), str(script_path), *sys.argv[1:]]
            code = subprocess.call(cmd, env=env)
            raise SystemExit(code)

    return False


def resolve_model_path(model_arg):
    """Resolve model path from CLI arg or sensible defaults."""
    if model_arg:
        model_path = Path(model_arg)
        if not model_path.is_absolute():
            model_path = (Path.cwd() / model_path).resolve()
        return str(model_path)

    candidates = [
        OUTPUTS_DIR / "final_model.keras",
        OUTPUTS_DIR / "best_model_Adam.keras",
    ]

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    best_models = sorted(OUTPUTS_DIR.glob("best_model_*.keras"))
    if best_models:
        return str(best_models[0])

    raise FileNotFoundError(
        f"No model found. Provide --model or place a model in {OUTPUTS_DIR} (e.g., final_model.keras)."
    )


def load_model(model_path):
    """Load trained model"""
    print(f"Loading model from: {model_path}")
    
    def iou_metric(y_true, y_pred):
        y_true = tf.clip_by_value(y_true, 0.0, 1.0)
        y_pred = tf.clip_by_value(y_pred, 0.0, 1.0)
        
        true_xmin, true_ymin, true_xmax, true_ymax = tf.split(y_true, 4, axis=-1)
        pred_xmin, pred_ymin, pred_xmax, pred_ymax = tf.split(y_pred, 4, axis=-1)
        
        inter_xmin = tf.maximum(true_xmin, pred_xmin)
        inter_ymin = tf.maximum(true_ymin, pred_ymin)
        inter_xmax = tf.minimum(true_xmax, pred_xmax)
        inter_ymax = tf.minimum(true_ymax, pred_ymax)
        
        inter_width = tf.maximum(inter_xmax - inter_xmin, 0.0)
        inter_height = tf.maximum(inter_ymax - inter_ymin, 0.0)
        intersection = inter_width * inter_height
        
        true_area = (true_xmax - true_xmin) * (true_ymax - true_ymin)
        pred_area = (pred_xmax - pred_xmin) * (pred_ymax - pred_ymin)
        union = true_area + pred_area - intersection
        
        iou = intersection / (union + keras.backend.epsilon())
        return tf.reduce_mean(iou)
    
    try:
        keras.config.enable_unsafe_deserialization()
        model = keras.models.load_model(
            model_path,
            custom_objects={"iou_metric": iou_metric},
            safe_mode=False
        )
    except:
        model = keras.models.load_model(
            model_path,
            custom_objects={"iou_metric": iou_metric}
        )
    
    print("✓ Model loaded successfully")
    return model


def compute_confidence(pred_box):
    """Estimate confidence from box geometry (heuristic, not a class probability)."""
    x1, y1, x2, y2 = [float(v) for v in pred_box]

    # Enforce valid coordinate ordering in normalized space.
    xmin, xmax = sorted((x1, x2))
    ymin, ymax = sorted((y1, y2))
    xmin = np.clip(xmin, 0.0, 1.0)
    ymin = np.clip(ymin, 0.0, 1.0)
    xmax = np.clip(xmax, 0.0, 1.0)
    ymax = np.clip(ymax, 0.0, 1.0)

    width = max(xmax - xmin, 0.0)
    height = max(ymax - ymin, 0.0)
    area = width * height

    # Typical cars in this resized setup tend to occupy a modest area range.
    size_score = np.clip((area - 0.002) / (0.10 - 0.002), 0.0, 1.0)

    # Penalize extreme aspect ratios that are unlikely for car boxes.
    aspect = width / (height + 1e-6)
    target_aspect = 1.8
    aspect_score = float(np.exp(-abs(np.log((aspect + 1e-6) / target_aspect))))

    # Penalize boxes that collapse onto image borders.
    border_hits = sum(
        [xmin <= 0.001, ymin <= 0.001, xmax >= 0.999, ymax >= 0.999]
    )
    border_penalty = 1.0 - 0.15 * border_hits

    confidence = (0.65 * size_score + 0.35 * aspect_score) * border_penalty
    confidence = float(np.clip(confidence, 0.0, 0.99))

    return confidence, (xmin, ymin, xmax, ymax), area


def predict_image(image_path, model, min_confidence=0.10, min_box_area=0.001):
    """Predict bounding box on single image"""
    # Load and preprocess image
    img = Image.open(image_path).convert("RGB")
    img_array = np.array(img)
    
    img_resized = img.resize((IMAGE_SIZE, IMAGE_SIZE))
    img_preprocessed = tf.keras.applications.resnet50.preprocess_input(
        np.array(img_resized, dtype=np.float32)
    )
    img_batch = np.expand_dims(img_preprocessed, axis=0)
    
    # Predict
    pred_box = model.predict(img_batch, verbose=0)[0]

    confidence, (xmin_n, ymin_n, xmax_n, ymax_n), area = compute_confidence(pred_box)

    # Suppress only when both confidence and area are too low.
    if confidence < min_confidence and area < min_box_area:
        return img_array, None, confidence

    # Denormalize
    height, width = img_array.shape[:2]
    xmin = int(xmin_n * width)
    ymin = int(ymin_n * height)
    xmax = int(xmax_n * width)
    ymax = int(ymax_n * height)

    return img_array, (xmin, ymin, xmax, ymax), confidence


def visualize_prediction(img_array, bbox, confidence, output_path=None):
    """Visualize prediction with green bounding box"""
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(img_array)

    if bbox is not None:
        xmin, ymin, xmax, ymax = bbox

        # Draw green bounding box
        rect = patches.Rectangle(
            (xmin, ymin),
            xmax - xmin,
            ymax - ymin,
            linewidth=3,
            edgecolor="lime",
            facecolor="none"
        )
        ax.add_patch(rect)

        # Add confidence label
        label_text = f"Confidence: {confidence:.2f}"
        ax.text(
            xmin + 5,
            max(10, ymin - 5),
            label_text,
            fontsize=12,
            color="white",
            weight="bold",
            bbox=dict(
                boxstyle="round,pad=0.7",
                facecolor="lime",
                alpha=0.85,
                edgecolor="white",
                linewidth=2
            )
        )
    else:
        ax.text(
            20,
            30,
            f"No car detected (confidence={confidence:.2f})",
            fontsize=12,
            color="white",
            weight="bold",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="red", alpha=0.75),
        )
    
    ax.axis("off")
    ax.set_title("Car Detection", fontsize=14, fontweight="bold")
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"✓ Saved visualization: {output_path}")
    
    plt.show()


def batch_predict(test_images_dir, model, output_dir, num_images=10, min_confidence=0.10, min_box_area=0.001):
    """Predict on multiple test images"""
    test_images_dir = Path(test_images_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Get test images
    image_files = list(test_images_dir.glob("*.jpg")) + list(test_images_dir.glob("*.png"))
    image_files = image_files[:num_images]
    
    print(f"\nRunning predictions on {len(image_files)} test images...")
    print("="*70)

    detected = 0
    skipped = 0
    
    for idx, img_path in enumerate(image_files, 1):
        try:
            img_array, bbox, confidence = predict_image(
                str(img_path), model, min_confidence=min_confidence, min_box_area=min_box_area
            )
            
            output_path = output_dir / f"detection_{idx:02d}_{img_path.stem}.png"
            
            fig, ax = plt.subplots(figsize=(12, 8))
            ax.imshow(img_array)
            
            if bbox is not None:
                xmin, ymin, xmax, ymax = bbox
                rect = patches.Rectangle(
                    (xmin, ymin), xmax - xmin, ymax - ymin,
                    linewidth=3, edgecolor="lime", facecolor="none"
                )
                ax.add_patch(rect)

                ax.text(
                    xmin + 5, max(10, ymin - 5),
                    f"Confidence: {confidence:.2f}",
                    fontsize=11, color="white", weight="bold",
                    bbox=dict(boxstyle="round,pad=0.7", facecolor="lime", alpha=0.85)
                )
                detected += 1
                print(f"[{idx}/{len(image_files)}] ✓ {img_path.name}")
                print(f"           Confidence: {confidence:.2f} | Box: ({xmin}, {ymin}, {xmax}, {ymax})")
            else:
                skipped += 1
                ax.text(
                    20,
                    30,
                    f"No car detected (confidence={confidence:.2f})",
                    fontsize=11,
                    color="white",
                    weight="bold",
                    bbox=dict(boxstyle="round,pad=0.6", facecolor="red", alpha=0.75),
                )
                print(f"[{idx}/{len(image_files)}] - {img_path.name} (no detection, confidence={confidence:.2f})")
            
            ax.axis("off")
            plt.savefig(output_path, dpi=100, bbox_inches="tight")
            plt.close()
            
        except Exception as e:
            print(f"[{idx}/{len(image_files)}] ✗ Error: {e}")
    
    print("="*70)
    print(f"Detections: {detected} | No-detection: {skipped}")
    print(f"✓ Batch predictions complete. Results saved to: {output_dir}")


# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="Car Detection - Inference")
    parser.add_argument("image_path", nargs="?", help="Path to single test image (positional shortcut)")
    parser.add_argument("--model", help="Path to saved model (.keras). If omitted, auto-selects from outputs/")
    parser.add_argument("--image", help="Path to single test image")
    parser.add_argument("--batch", help="Path to directory of test images")
    parser.add_argument("--output", help="Output directory or file path")
    parser.add_argument("--num", type=int, default=10, help="Number of images to process in batch mode")
    parser.add_argument("--min-confidence", type=float, default=0.10, help="Minimum confidence used with min-box-area to suppress detections")
    parser.add_argument("--min-box-area", type=float, default=0.001, help="Minimum normalized box area used with min-confidence to suppress detections")
    
    args = parser.parse_args()
    
    # Resolve model and image input
    model_path = resolve_model_path(args.model)
    image_input = args.image or args.image_path

    # Load model
    try:
        model = load_model(model_path)
    except Exception as exc:
        maybe_forward_with_compatible_python(exc)
        raise
    
    if image_input:
        # Single image prediction
        print(f"\nPredicting on: {image_input}")
        img_array, bbox, confidence = predict_image(
            image_input,
            model,
            min_confidence=args.min_confidence,
            min_box_area=args.min_box_area,
        )
        print(f"Confidence: {confidence:.2f}")
        if bbox is not None:
            print(f"Bounding Box: {bbox}")
        else:
            print("Bounding Box: None (filtered as no detection)")
        
        output_path = resolve_output_path(args.output)
        visualize_prediction(img_array, bbox, confidence, output_path)
    
    elif args.batch:
        # Batch prediction
        default_batch_output = OUTPUTS_DIR / "batch_predictions"
        output_dir = resolve_output_path(args.output) or str(default_batch_output)
        batch_predict(
            args.batch,
            model,
            output_dir,
            args.num,
            min_confidence=args.min_confidence,
            min_box_area=args.min_box_area,
        )
    
    else:
        print("Error: Provide image_path (positional), --image, or --batch argument")


if __name__ == "__main__":
    main()
