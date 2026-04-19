"""
Evaluate car bounding box predictions on labeled images.
Saves visualized correct and incorrect predictions and a CSV summary.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from tensorflow import keras

IMAGE_SIZE = 224
IMAGE_WIDTH = 676
IMAGE_HEIGHT = 380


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


def load_model(model_path):
    keras.config.enable_unsafe_deserialization()
    return keras.models.load_model(
        model_path,
        custom_objects={"iou_metric": iou_metric},
        safe_mode=False,
    )


def preprocess_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img_np = np.array(img)

    img_resized = img.resize((IMAGE_SIZE, IMAGE_SIZE))
    img_preprocessed = tf.keras.applications.resnet50.preprocess_input(
        np.array(img_resized, dtype=np.float32)
    )
    return img_np, np.expand_dims(img_preprocessed, axis=0)


def denorm_box(norm_box, width, height):
    x1, y1, x2, y2 = [float(v) for v in norm_box]
    xmin, xmax = sorted((np.clip(x1, 0.0, 1.0), np.clip(x2, 0.0, 1.0)))
    ymin, ymax = sorted((np.clip(y1, 0.0, 1.0), np.clip(y2, 0.0, 1.0)))
    return (
        int(xmin * width),
        int(ymin * height),
        int(xmax * width),
        int(ymax * height),
    )


def compute_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter_w = max(ix2 - ix1, 0)
    inter_h = max(iy2 - iy1, 0)
    inter_area = inter_w * inter_h

    area_a = max(ax2 - ax1, 0) * max(ay2 - ay1, 0)
    area_b = max(bx2 - bx1, 0) * max(by2 - by1, 0)
    union = area_a + area_b - inter_area

    return float(inter_area / union) if union > 0 else 0.0


def draw_and_save(image_np, gt_box, pred_box, iou, out_path):
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(image_np)

    gx1, gy1, gx2, gy2 = gt_box
    gt_rect = patches.Rectangle(
        (gx1, gy1), gx2 - gx1, gy2 - gy1,
        linewidth=3, edgecolor="deepskyblue", facecolor="none", label="Ground Truth"
    )
    ax.add_patch(gt_rect)

    px1, py1, px2, py2 = pred_box
    pred_rect = patches.Rectangle(
        (px1, py1), px2 - px1, py2 - py1,
        linewidth=3, edgecolor="lime", facecolor="none", label="Prediction"
    )
    ax.add_patch(pred_rect)

    ax.text(
        12,
        24,
        f"IoU: {iou:.3f}",
        fontsize=12,
        color="white",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="black", alpha=0.7),
    )

    ax.axis("off")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def evaluate(model_path, test_csv, images_dir, output_dir, threshold, only_correct):
    output_dir = Path(output_dir)
    correct_dir = output_dir / "correct"
    incorrect_dir = output_dir / "incorrect"
    correct_dir.mkdir(parents=True, exist_ok=True)
    if not only_correct:
        incorrect_dir.mkdir(parents=True, exist_ok=True)
    elif incorrect_dir.exists():
        for stale_file in incorrect_dir.glob("*"):
            if stale_file.is_file():
                stale_file.unlink()
        incorrect_dir.rmdir()

    df = pd.read_csv(test_csv)
    df.columns = ["image", "xmin", "ymin", "xmax", "ymax"]

    # Keep one target box per image for this one-box model.
    df["box_area"] = (pd.to_numeric(df["xmax"], errors="coerce") - pd.to_numeric(df["xmin"], errors="coerce")) * (
        pd.to_numeric(df["ymax"], errors="coerce") - pd.to_numeric(df["ymin"], errors="coerce")
    )
    df = (
        df.sort_values("box_area", ascending=False)
        .drop_duplicates(subset=["image"], keep="first")
        .reset_index(drop=True)
    )

    model = load_model(model_path)

    rows = []
    saved_correct = 0
    saved_incorrect = 0

    for _, row in df.iterrows():
        image_name = row["image"]
        image_path = Path(images_dir) / image_name
        if not image_path.exists():
            continue

        image_np, img_batch = preprocess_image(image_path)
        pred_norm = model.predict(img_batch, verbose=0)[0]

        h, w = image_np.shape[:2]
        pred_box = denorm_box(pred_norm, w, h)
        gt_box = (
            int(row["xmin"]),
            int(row["ymin"]),
            int(row["xmax"]),
            int(row["ymax"]),
        )

        iou = compute_iou(pred_box, gt_box)
        is_correct = iou >= threshold

        out_name = f"{Path(image_name).stem}_iou_{iou:.3f}.png"
        if is_correct:
            out_path = correct_dir / out_name
            draw_and_save(image_np, gt_box, pred_box, iou, out_path)
            saved_correct += 1
        elif not only_correct:
            out_path = incorrect_dir / out_name
            draw_and_save(image_np, gt_box, pred_box, iou, out_path)
            saved_incorrect += 1

        rows.append(
            {
                "image": image_name,
                "gt_xmin": gt_box[0],
                "gt_ymin": gt_box[1],
                "gt_xmax": gt_box[2],
                "gt_ymax": gt_box[3],
                "pred_xmin": pred_box[0],
                "pred_ymin": pred_box[1],
                "pred_xmax": pred_box[2],
                "pred_ymax": pred_box[3],
                "iou": iou,
                "threshold": threshold,
                "is_correct": is_correct,
                "saved_path": str(out_path) if (is_correct or not only_correct) else "",
            }
        )

    summary_df = pd.DataFrame(rows)
    summary_path = output_dir / "evaluation_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print(f"Evaluated: {len(summary_df)} images")
    print(f"Correct (IoU >= {threshold}): {int(summary_df['is_correct'].sum())}")
    print(f"Saved correct images: {saved_correct}")
    if not only_correct:
        print(f"Saved incorrect images: {saved_incorrect}")
    print(f"Summary CSV: {summary_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate car detection model on labeled images")
    parser.add_argument("--model", required=True, help="Path to .keras model")
    parser.add_argument("--test-csv", required=True, help="Path to labeled CSV")
    parser.add_argument("--images-dir", required=True, help="Directory containing images")
    parser.add_argument("--output-dir", default="outputs/eval", help="Evaluation output directory")
    parser.add_argument("--threshold", type=float, default=0.5, help="IoU threshold for correctness")
    parser.add_argument("--only-correct", action="store_true", help="Save only correct predictions")
    args = parser.parse_args()

    evaluate(
        model_path=args.model,
        test_csv=args.test_csv,
        images_dir=args.images_dir,
        output_dir=args.output_dir,
        threshold=args.threshold,
        only_correct=args.only_correct,
    )


if __name__ == "__main__":
    main()
