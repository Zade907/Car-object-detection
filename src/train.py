"""
Car Bounding Box Detection - Training Script
Trains ResNet50 with 4 different optimizers and compares performance
"""

import os
import argparse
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
BEST_OPTIMIZER_BY = "val_iou"  # "val_loss" or "val_iou"

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================================
# DATA LOADING & PREPROCESSING
# ============================================================================
def load_data():
    """Load and preprocess training data"""
    print("Loading data...")
    raw_df = pd.read_csv(TRAIN_CSV)
    raw_df.columns = ["image", "xmin", "ymin", "xmax", "ymax"]
    
    for col in ["xmin", "ymin", "xmax", "ymax"]:
        raw_df[col] = pd.to_numeric(raw_df[col], errors="coerce")

    # This model predicts one box per image. The dataset has multiple car boxes per
    # image, which creates conflicting supervision and causes "average center box"
    # collapse. Keep one representative target per image (largest box).
    raw_df["box_area"] = (raw_df["xmax"] - raw_df["xmin"]) * (raw_df["ymax"] - raw_df["ymin"])
    df = (
        raw_df.sort_values("box_area", ascending=False)
        .drop_duplicates(subset=["image"], keep="first")
        .reset_index(drop=True)
    )
    
    df["image_path"] = df["image"].apply(lambda x: str(TRAIN_IMAGES_DIR / x))
    
    # Normalize coordinates
    df["xmin_norm"] = df["xmin"] / IMAGE_WIDTH
    df["ymin_norm"] = df["ymin"] / IMAGE_HEIGHT
    df["xmax_norm"] = df["xmax"] / IMAGE_WIDTH
    df["ymax_norm"] = df["ymax"] / IMAGE_HEIGHT
    
    print(f"✓ Loaded {len(raw_df)} annotations across {raw_df['image'].nunique()} unique images")
    print(f"✓ Using {len(df)} one-box targets (largest car per image)")
    return df


def load_image(path, training=False):
    """Load and preprocess image"""
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, (IMAGE_SIZE, IMAGE_SIZE))

    if training:
        image = tf.image.random_flip_left_right(image)
        image = tf.image.random_brightness(image, max_delta=0.08)
        image = tf.image.random_contrast(image, lower=0.9, upper=1.1)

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
        lambda path, box: (load_image(path, training=training), box),
        num_parallel_calls=tf.data.AUTOTUNE,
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
        loss=keras.losses.Huber(delta=0.1),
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


def compare_optimizers(train_ds, val_ds, optimizer_names=None):
    """Train and compare all 4 optimizers"""
    optimizers = {
        "Adam": keras.optimizers.Adam(learning_rate=1e-4),
        "SGD": keras.optimizers.SGD(learning_rate=1e-3, momentum=0.9),
        "RMSprop": keras.optimizers.RMSprop(learning_rate=1e-4),
        "Adagrad": keras.optimizers.Adagrad(learning_rate=1e-2),
    }

    if optimizer_names:
        optimizers = {name: optimizers[name] for name in optimizer_names if name in optimizers}
        if not optimizers:
            raise ValueError("No valid optimizers selected. Choose from: Adam, SGD, RMSprop, Adagrad")
    
    results = {}
    models = {}
    
    for opt_name, optimizer in optimizers.items():
        model, base_model = create_model()
        history, elapsed = train_with_optimizer(
            train_ds, val_ds, opt_name, optimizer, model, base_model
        )

        val_loss_history = history.history["val_loss"]
        val_iou_history = history.history["val_iou_metric"]
        best_val_loss = float(np.min(val_loss_history))
        best_val_iou = float(np.max(val_iou_history))
        best_val_loss_epoch = int(np.argmin(val_loss_history)) + 1
        best_val_iou_epoch = int(np.argmax(val_iou_history)) + 1
        
        results[opt_name] = {
            "history": history,
            "time": elapsed,
            "final_loss": history.history["loss"][-1],
            "final_val_loss": history.history["val_loss"][-1],
            "final_iou": history.history["iou_metric"][-1],
            "final_val_iou": history.history["val_iou_metric"][-1],
            "best_val_loss": best_val_loss,
            "best_val_iou": best_val_iou,
            "best_val_loss_epoch": best_val_loss_epoch,
            "best_val_iou_epoch": best_val_iou_epoch,
        }
        models[opt_name] = model
    
    return results, models


def plot_comparison(results, output_path="outputs/optimizer_comparison.png"):
    """Plot clean optimizer comparison curves and summary bars."""
    plt.style.use("seaborn-v0_8-whitegrid")
    colors = {
        "Adam": "#1f77b4",
        "SGD": "#ff7f0e",
        "RMSprop": "#2ca02c",
        "Adagrad": "#d62728",
    }

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Optimizer Comparison: Training Curves", fontsize=16, fontweight="bold")

    metric_specs = [
        ("loss", "Training Loss", "MSE"),
        ("val_loss", "Validation Loss", "MSE"),
        ("iou_metric", "Training IoU", "IoU"),
        ("val_iou_metric", "Validation IoU", "IoU"),
    ]

    for ax, (metric_key, title, y_label) in zip(axes.ravel(), metric_specs):
        for opt, res in results.items():
            values = res["history"].history[metric_key]
            epochs = np.arange(1, len(values) + 1)
            ax.plot(
                epochs,
                values,
                label=opt,
                linewidth=2.2,
                color=colors.get(opt),
                alpha=0.95,
            )

            # Highlight best point for validation metrics only.
            if metric_key == "val_loss":
                best_idx = int(np.argmin(values))
                ax.scatter(
                    epochs[best_idx],
                    values[best_idx],
                    color=colors.get(opt),
                    s=35,
                    zorder=3,
                )
            elif metric_key == "val_iou_metric":
                best_idx = int(np.argmax(values))
                ax.scatter(
                    epochs[best_idx],
                    values[best_idx],
                    color=colors.get(opt),
                    s=35,
                    zorder=3,
                )

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(y_label)
        ax.set_xticks(np.arange(1, EPOCHS + 1))
        ax.grid(True, linestyle="--", alpha=0.35)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.01))
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    print(f"\n✓ Saved comparison curves: {output_path}")
    plt.close(fig)

    # Clean bar summary for quick comparison in reports/presentations.
    summary_path = Path(output_path).with_name("optimizer_comparison_clean.png")
    optimizers = list(results.keys())
    best_val_loss = [results[o]["best_val_loss"] for o in optimizers]
    best_val_iou = [results[o]["best_val_iou"] for o in optimizers]
    times = [results[o]["time"] for o in optimizers]

    fig2, axes2 = plt.subplots(1, 3, figsize=(15, 4.8))
    fig2.suptitle("Optimizer Comparison: Best Validation Metrics", fontsize=15, fontweight="bold")

    x = np.arange(len(optimizers))
    bar_colors = [colors.get(o) for o in optimizers]

    axes2[0].bar(x, best_val_loss, color=bar_colors)
    axes2[0].set_title("Best Validation Loss (lower better)")
    axes2[0].set_xticks(x, optimizers, rotation=15)
    axes2[0].set_ylabel("MSE")

    axes2[1].bar(x, best_val_iou, color=bar_colors)
    axes2[1].set_title("Best Validation IoU (higher better)")
    axes2[1].set_xticks(x, optimizers, rotation=15)
    axes2[1].set_ylabel("IoU")

    axes2[2].bar(x, times, color=bar_colors)
    axes2[2].set_title("Training Time")
    axes2[2].set_xticks(x, optimizers, rotation=15)
    axes2[2].set_ylabel("Seconds")

    for ax in axes2:
        ax.grid(True, axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(summary_path, dpi=180, bbox_inches="tight")
    print(f"✓ Saved clean summary chart: {summary_path}")
    plt.close(fig2)


def print_summary(results, selection_metric=BEST_OPTIMIZER_BY):
    """Print summary table and return selected optimizer."""
    print("\n" + "="*100)
    print("OPTIMIZER COMPARISON SUMMARY")
    print("="*100)
    print(
        f"{'Optimizer':<12} {'Final ValLoss':<14} {'Best ValLoss':<14} "
        f"{'Final ValIoU':<14} {'Best ValIoU':<14} {'Time (s)':<10}"
    )
    print("-"*100)

    for opt_name, res in results.items():
        print(
            f"{opt_name:<12} {res['final_val_loss']:<14.6f} {res['best_val_loss']:<14.6f} "
            f"{res['final_val_iou']:<14.6f} {res['best_val_iou']:<14.6f} {res['time']:<10.2f}"
        )

    rank_by_loss = sorted(results.items(), key=lambda x: x[1]["best_val_loss"])
    rank_by_iou = sorted(results.items(), key=lambda x: x[1]["best_val_iou"], reverse=True)

    print("\nRanking by best validation loss (lower is better):")
    for rank, (opt_name, res) in enumerate(rank_by_loss, 1):
        print(f"  {rank}. {opt_name:<10} best_val_loss={res['best_val_loss']:.6f} (epoch {res['best_val_loss_epoch']})")

    print("\nRanking by best validation IoU (higher is better):")
    for rank, (opt_name, res) in enumerate(rank_by_iou, 1):
        print(f"  {rank}. {opt_name:<10} best_val_iou={res['best_val_iou']:.6f} (epoch {res['best_val_iou_epoch']})")

    if selection_metric == "val_iou":
        best_opt = rank_by_iou[0][0]
    else:
        best_opt = rank_by_loss[0][0]

    print("="*100)
    print(f"\nSelection metric: {selection_metric}")
    print(f"🏆 SELECTED OPTIMIZER: {best_opt}")
    print(f"   Best Validation Loss: {results[best_opt]['best_val_loss']:.6f}")
    print(f"   Best Validation IoU: {results[best_opt]['best_val_iou']:.6f}\n")
    
    return best_opt


def save_summary_csv(results, output_path):
    """Save optimizer comparison summary to CSV for reproducible reporting."""
    rows = []
    for opt_name, res in results.items():
        rows.append(
            {
                "optimizer": opt_name,
                "final_val_loss": res["final_val_loss"],
                "best_val_loss": res["best_val_loss"],
                "final_val_iou": res["final_val_iou"],
                "best_val_iou": res["best_val_iou"],
                "best_val_loss_epoch": res["best_val_loss_epoch"],
                "best_val_iou_epoch": res["best_val_iou_epoch"],
                "time_seconds": res["time"],
            }
        )

    summary_df = pd.DataFrame(rows)
    summary_df = summary_df.sort_values("best_val_loss", ascending=True)
    summary_df.to_csv(output_path, index=False)
    print(f"✓ Saved optimizer summary: {output_path}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="Train car bounding box model")
    parser.add_argument(
        "--optimizers",
        nargs="+",
        default=["Adam", "SGD", "RMSprop", "Adagrad"],
        help="Optimizers to train (e.g., --optimizers Adam)",
    )
    args = parser.parse_args()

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
    
    selected_optimizers = [opt.strip() for opt in args.optimizers]
    print(f"Selected optimizers: {', '.join(selected_optimizers)}")

    # Train with selected optimizers
    results, models = compare_optimizers(train_ds, val_ds, optimizer_names=selected_optimizers)
    
    # Print summary
    best_optimizer = print_summary(results, selection_metric=BEST_OPTIMIZER_BY)
    save_summary_csv(results, OUTPUT_DIR / "optimizer_summary.csv")
    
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
        loss=keras.losses.Huber(delta=0.1),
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
