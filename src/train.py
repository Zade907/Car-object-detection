"""
Car Bounding Box Detection - Training Script
Trains ResNet50 with 4 different optimizers and compares performance
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from pathlib import Path
import time

# ============================================================================
# CONFIGURATION
# ============================================================================
DATA_DIR = Path(r"C:/Users/athni/Downloads/archive (1)/data")
TRAIN_CSV = DATA_DIR / "train_solution_bounding_boxes (1).csv"
TRAIN_IMAGES_DIR = DATA_DIR / "training_images"

IMAGE_WIDTH = 676
IMAGE_HEIGHT = 380
IMAGE_SIZE = 224  # Standard size for ResNet50 with pre-trained weights
BATCH_SIZE = 32
EPOCHS = 15

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================================
# DATA LOADING & PREPROCESSING
# ============================================================================
def load_data():
    """Load and preprocess training data"""
    print("Loading data...")
    df = pd.read_csv(TRAIN_CSV)
    df.columns = ["image", "xmin", "ymin", "xmax", "ymax"]
    
    for col in ["xmin", "ymin", "xmax", "ymax"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    
    df["image_path"] = df["image"].apply(lambda x: str(TRAIN_IMAGES_DIR / x))
    
    # Normalize coordinates
    df["xmin_norm"] = df["xmin"] / IMAGE_WIDTH
    df["ymin_norm"] = df["ymin"] / IMAGE_HEIGHT
    df["xmax_norm"] = df["xmax"] / IMAGE_WIDTH
    df["ymax_norm"] = df["ymax"] / IMAGE_HEIGHT
    
    print(f"✓ Loaded {len(df)} annotations, {df['image'].nunique()} unique images")
    return df


def load_image(path):
    """Load and preprocess image"""
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
    image = tf.cast(image, tf.float32)
    # ResNet50 preprocessing: scale to [-1, 1]
    image = tf.keras.applications.resnet50.preprocess_input(image)
    return image


def make_dataset(frame, training=False, batch_size=BATCH_SIZE):
    """Create tf.data.Dataset for efficient training"""
    paths = frame["image_path"].values
    boxes = frame[["xmin_norm", "ymin_norm", "xmax_norm", "ymax_norm"]].values.astype("float32")
    
    dataset = tf.data.Dataset.from_tensor_slices((paths, boxes))
    
    if training:
        dataset = dataset.shuffle(buffer_size=len(frame), reshuffle_each_iteration=True)
    
    dataset = dataset.map(
        lambda path, box: (load_image(path), box),
        num_parallel_calls=tf.data.AUTOTUNE
    )
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset


# ============================================================================
# MODEL DEFINITION
# ============================================================================
def create_model():
    """Create ResNet50-based bounding box regression model"""
    base_model = keras.applications.ResNet50(
        include_top=False,
        weights="imagenet",  # Pre-trained ImageNet weights for transfer learning
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        pooling="avg",
    )
    base_model.trainable = False  # Freeze backbone initially
    
    inputs = keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    x = base_model(inputs, training=False)
    x = keras.layers.Dense(512, activation="relu")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Dropout(0.4)(x)
    x = keras.layers.Dense(256, activation="relu")(x)
    x = keras.layers.Dropout(0.3)(x)
    outputs = keras.layers.Dense(4, activation="sigmoid")(x)
    
    model = keras.Model(inputs, outputs)
    return model, base_model


def iou_metric(y_true, y_pred):
    """Custom IoU metric for bounding box evaluation"""
    # Ensure valid box coordinates
    y_true = tf.clip_by_value(y_true, 0.0, 1.0)
    y_pred = tf.clip_by_value(y_pred, 0.0, 1.0)
    
    # Split coordinates
    true_xmin, true_ymin, true_xmax, true_ymax = tf.split(y_true, 4, axis=-1)
    pred_xmin, pred_ymin, pred_xmax, pred_ymax = tf.split(y_pred, 4, axis=-1)
    
    # Calculate intersection
    inter_xmin = tf.maximum(true_xmin, pred_xmin)
    inter_ymin = tf.maximum(true_ymin, pred_ymin)
    inter_xmax = tf.minimum(true_xmax, pred_xmax)
    inter_ymax = tf.minimum(true_ymax, pred_ymax)
    
    inter_width = tf.maximum(inter_xmax - inter_xmin, 0.0)
    inter_height = tf.maximum(inter_ymax - inter_ymin, 0.0)
    intersection = inter_width * inter_height
    
    # Calculate union
    true_area = (true_xmax - true_xmin) * (true_ymax - true_ymin)
    pred_area = (pred_xmax - pred_xmin) * (pred_ymax - pred_ymin)
    union = true_area + pred_area - intersection
    
    iou = intersection / (union + keras.backend.epsilon())
    return tf.reduce_mean(iou)


# ============================================================================
# TRAINING
# ============================================================================
def train_with_optimizer(train_ds, val_ds, optimizer_name, optimizer, model, base_model):
    """Train model with specified optimizer"""
    print(f"\n{'='*70}")
    print(f"Training with {optimizer_name}")
    print(f"{'='*70}")
    
    # Compile
    model.compile(
        optimizer=optimizer,
        loss="mse",
        metrics=[iou_metric],
    )
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_iou_metric",
            mode="max",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_iou_metric",
            mode="max",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
    ]
    
    # Train
    start_time = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )
    elapsed = time.time() - start_time
    
    return history, elapsed


def compare_optimizers(train_ds, val_ds):
    """Train and compare all 4 optimizers"""
    optimizers = {
        "Adam": keras.optimizers.Adam(learning_rate=1e-4),
        "SGD": keras.optimizers.SGD(learning_rate=1e-3, momentum=0.9),
        "RMSprop": keras.optimizers.RMSprop(learning_rate=1e-4),
        "Adagrad": keras.optimizers.Adagrad(learning_rate=1e-2),
    }
    
    results = {}
    models = {}
    
    for opt_name, optimizer in optimizers.items():
        model, base_model = create_model()
        history, elapsed = train_with_optimizer(
            train_ds, val_ds, opt_name, optimizer, model, base_model
        )
        
        results[opt_name] = {
            "history": history,
            "time": elapsed,
            "final_loss": history.history["loss"][-1],
            "final_val_loss": history.history["val_loss"][-1],
            "final_iou": history.history["iou_metric"][-1],
            "final_val_iou": history.history["val_iou_metric"][-1],
        }
        models[opt_name] = model
    
    return results, models


def plot_comparison(results, output_path="outputs/optimizer_comparison.png"):
    """Plot optimizer comparison"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Optimizer Comparison: Adam vs SGD vs RMSprop vs Adagrad", fontsize=16, fontweight="bold")
    
    # Training Loss
    ax = axes[0, 0]
    for opt, res in results.items():
        ax.plot(res["history"].history["loss"], marker="o", label=opt, linewidth=2)
    ax.set_title("Training Loss", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Validation Loss
    ax = axes[0, 1]
    for opt, res in results.items():
        ax.plot(res["history"].history["val_loss"], marker="s", label=opt, linewidth=2)
    ax.set_title("Validation Loss", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Training IoU
    ax = axes[1, 0]
    for opt, res in results.items():
        ax.plot(res["history"].history["iou_metric"], marker="^", label=opt, linewidth=2)
    ax.set_title("Training IoU", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("IoU Metric")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Validation IoU
    ax = axes[1, 1]
    for opt, res in results.items():
        ax.plot(res["history"].history["val_iou_metric"], marker="d", label=opt, linewidth=2)
    ax.set_title("Validation IoU", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("IoU Metric")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\n✓ Saved comparison plot: {output_path}")
    plt.close()


def print_summary(results):
    """Print summary table"""
    print("\n" + "="*100)
    print("OPTIMIZER COMPARISON SUMMARY")
    print("="*100)
    print(f"{'Optimizer':<12} {'Val Loss':<12} {'Val IoU':<12} {'Time (s)':<12} {'Rank':<8}")
    print("-"*100)
    
    sorted_results = sorted(results.items(), key=lambda x: x[1]["final_val_loss"])
    for rank, (opt_name, res) in enumerate(sorted_results, 1):
        print(
            f"{opt_name:<12} {res['final_val_loss']:<12.6f} {res['final_val_iou']:<12.6f} "
            f"{res['time']:<12.2f} {'🥇' if rank == 1 else '🥈' if rank == 2 else '🥉' if rank == 3 else '  ':<8}"
        )
    
    best_opt = sorted_results[0][0]
    print("="*100)
    print(f"\n🏆 BEST OPTIMIZER: {best_opt}")
    print(f"   Validation Loss: {sorted_results[0][1]['final_val_loss']:.6f}")
    print(f"   Validation IoU: {sorted_results[0][1]['final_val_iou']:.6f}\n")
    
    return best_opt


# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    print("\n" + "="*70)
    print("CAR DETECTION - OPTIMIZER COMPARISON STUDY")
    print("="*70)
    
    # Load data
    df = load_data()
    
    # Split train/val
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, shuffle=True)
    print(f"Train: {len(train_df)} | Val: {len(val_df)}")
    
    # Create datasets
    train_ds = make_dataset(train_df, training=True)
    val_ds = make_dataset(val_df, training=False)
    
    # Train with all optimizers
    results, models = compare_optimizers(train_ds, val_ds)
    
    # Print summary
    best_optimizer = print_summary(results)
    
    # Plot comparison
    plot_comparison(results, OUTPUT_DIR / "optimizer_comparison.png")
    
    # Save best model
    best_model = models[best_optimizer]
    best_model_path = OUTPUT_DIR / f"best_model_{best_optimizer}.keras"
    best_model.save(best_model_path)
    print(f"✓ Saved best model: {best_model_path}\n")
    
    # Fine-tuning phase (optional)
    print("="*70)
    print("FINE-TUNING BEST MODEL")
    print("="*70)
    
    model, base_model = create_model()
    model.set_weights(best_model.get_weights())
    
    # Unfreeze top layers of ResNet50
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    
    # Compile with lower learning rate
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss="mse",
        metrics=[iou_metric],
    )
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=5,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_iou_metric", mode="max", patience=2, restore_best_weights=True
            )
        ],
        verbose=1,
    )
    
    # Save final model
    final_model_path = OUTPUT_DIR / "final_model.keras"
    model.save(final_model_path)
    print(f"✓ Saved final fine-tuned model: {final_model_path}\n")


if __name__ == "__main__":
    main()
