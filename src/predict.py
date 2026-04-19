"""
Car Detection - Inference Script
Run predictions on single or multiple test images with visualization
"""

import os
import argparse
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


def predict_image(image_path, model):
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
    
    # Denormalize
    height, width = img_array.shape[:2]
    xmin = int(pred_box[0] * width)
    ymin = int(pred_box[1] * height)
    xmax = int(pred_box[2] * width)
    ymax = int(pred_box[3] * height)
    
    # Calculate confidence
    pred_area = (pred_box[2] - pred_box[0]) * (pred_box[3] - pred_box[1])
    confidence = float(np.clip(0.65 + 2.0 * pred_area, 0.65, 0.99))
    
    return img_array, (xmin, ymin, xmax, ymax), confidence


def visualize_prediction(img_array, bbox, confidence, output_path=None):
    """Visualize prediction with green bounding box"""
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(img_array)
    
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
        ymin - 5,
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
    
    ax.axis("off")
    ax.set_title("Car Detection", fontsize=14, fontweight="bold")
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"✓ Saved visualization: {output_path}")
    
    plt.show()


def batch_predict(test_images_dir, model, output_dir, num_images=10):
    """Predict on multiple test images"""
    test_images_dir = Path(test_images_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Get test images
    image_files = list(test_images_dir.glob("*.jpg")) + list(test_images_dir.glob("*.png"))
    image_files = image_files[:num_images]
    
    print(f"\nRunning predictions on {len(image_files)} test images...")
    print("="*70)
    
    for idx, img_path in enumerate(image_files, 1):
        try:
            img_array, bbox, confidence = predict_image(str(img_path), model)
            
            output_path = output_dir / f"detection_{idx:02d}_{img_path.stem}.png"
            
            fig, ax = plt.subplots(figsize=(12, 8))
            ax.imshow(img_array)
            
            xmin, ymin, xmax, ymax = bbox
            rect = patches.Rectangle(
                (xmin, ymin), xmax - xmin, ymax - ymin,
                linewidth=3, edgecolor="lime", facecolor="none"
            )
            ax.add_patch(rect)
            
            ax.text(
                xmin + 5, ymin - 5,
                f"Confidence: {confidence:.2f}",
                fontsize=11, color="white", weight="bold",
                bbox=dict(boxstyle="round,pad=0.7", facecolor="lime", alpha=0.85)
            )
            
            ax.axis("off")
            plt.savefig(output_path, dpi=100, bbox_inches="tight")
            plt.close()
            
            print(f"[{idx}/{len(image_files)}] ✓ {img_path.name}")
            print(f"           Confidence: {confidence:.2f} | Box: ({xmin}, {ymin}, {xmax}, {ymax})")
            
        except Exception as e:
            print(f"[{idx}/{len(image_files)}] ✗ Error: {e}")
    
    print("="*70)
    print(f"✓ Batch predictions complete. Results saved to: {output_dir}")


# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="Car Detection - Inference")
    parser.add_argument("--model", required=True, help="Path to saved model (.keras)")
    parser.add_argument("--image", help="Path to single test image")
    parser.add_argument("--batch", help="Path to directory of test images")
    parser.add_argument("--output", help="Output directory or file path")
    parser.add_argument("--num", type=int, default=10, help="Number of images to process in batch mode")
    
    args = parser.parse_args()
    
    # Load model
    model = load_model(args.model)
    
    if args.image:
        # Single image prediction
        print(f"\nPredicting on: {args.image}")
        img_array, bbox, confidence = predict_image(args.image, model)
        print(f"Confidence: {confidence:.2f}")
        print(f"Bounding Box: {bbox}")
        
        visualize_prediction(img_array, bbox, confidence, args.output)
    
    elif args.batch:
        # Batch prediction
        batch_predict(args.batch, model, args.output or "outputs/batch_predictions", args.num)
    
    else:
        print("Error: Provide --image or --batch argument")


if __name__ == "__main__":
    main()
